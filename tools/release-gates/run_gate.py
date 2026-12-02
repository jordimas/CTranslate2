"""Release gate: compare candidate ctranslate2 against latest PyPI release.

Creates two venvs, runs the same tasks in each, exits non-zero on quality
regressions or confirmed performance regressions.
"""

import argparse
from collections import namedtuple
import glob
import json
import math
import os
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import urllib.request
import venv

import tasks

ROOT = pathlib.Path(__file__).resolve().parent

# (threshold, higher_is_better, relative).
# Relative thresholds are fractions of the baseline; others are absolute deltas.
RULES = {
    "whisper_wer": {
        "wer":         (0.01,  False, False),   # +1 WER percentage point
        "rtf_inverse": (0.10,  True,  True),   # >10% throughput drop
    },
    "opus_bleu": {
        "bleu":           (1.0,  True, False),  # -1 BLEU point
        "tokens_per_sec": (0.10, True, True),
    },
    "whisper_small_wer": {
        "wer":         (0.01,  False, False),
        "rtf_inverse": (0.10,  True,  True),
    },
    "whisper_medium_wer": {
        "wer":         (0.01,  False, False),
        "rtf_inverse": (0.10,  True,  True),
    },
    "gemma_generation": {
        "tokens_per_sec": (0.10, True, True),
    },
    "gemma_1b_generation": {
        "tokens_per_sec": (0.10, True, True),
    },
}


MetricResult = namedtuple("MetricResult", "baseline candidate failed performance")

MEASUREMENT_PAIRS = 3
CONFIRMATION_PAIRS = 5


def latest_version(pkg="ctranslate2"):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=30) as r:
        return json.load(r)["info"]["version"]


def is_intel_mac():
    return sys.platform == "darwin" and platform.machine() == "x86_64"


def create_conda_env(path):
    """Create the env with PyTorch from conda-forge.

    PyPI has no PyTorch wheels for Intel macOS newer than 2.2.2, which is too old for
    the pinned transformers. conda-forge still builds osx-64 packages, so torch is
    installed from there; pip then sees the pinned version as already satisfied.
    micromamba must be installed on the runner.

    The wheel bundles its own libiomp5; see share_openmp_runtime().
    """
    pin = re.search(r"^torch==([\w.]+)", (ROOT / "requirements.txt").read_text(), re.M)
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    subprocess.check_call(["micromamba", "create", "-y", "-q", "-p", path,
                           "-c", "conda-forge", "--override-channels",
                           f"python={py_version}", f"pytorch={pin.group(1)}=cpu_mkl*"])


def share_openmp_runtime(py, env_path):
    """Make the ctranslate2 wheel use the env's OpenMP runtime instead of its own.

    The wheel bundles libiomp5; conda's torch loads libomp from the env in the same
    process. Two OpenMP runtimes segfault when they start worker threads
    (KMP_DUPLICATE_LIB_OK does not help), and a *copy* of libomp is still a second
    runtime ("OMP: Error #15"). Linking the bundled libiomp5 to the very same file
    torch loads leaves a single runtime. Only the installed copy is modified.
    """
    ct2_dir = subprocess.check_output(
        [py, "-c", "import ctranslate2, os; print(os.path.dirname(ctranslate2.__file__))"],
        text=True).strip()
    bundled = os.path.join(ct2_dir, ".dylibs", "libiomp5.dylib")
    os.remove(bundled)
    os.symlink(os.path.realpath(os.path.join(env_path, "lib", "libomp.dylib")), bundled)


def make_venv(path, ct2_spec):
    if is_intel_mac():
        shutil.rmtree(path, ignore_errors=True)
        create_conda_env(path)
    else:
        venv.EnvBuilder(with_pip=True, clear=True).create(path)
    if sys.platform == "win32":
        py = os.path.join(path, "Scripts", "python.exe")
    else:
        py = os.path.join(path, "bin", "python")
    subprocess.check_call([py, "-m", "pip", "install", "-q", "-U", "pip"])
    subprocess.check_call([py, "-m", "pip", "install", "-q", ct2_spec,
                           "-r", str(ROOT / "requirements.txt")])
    if is_intel_mac():
        share_openmp_runtime(py, path)
    return py


def convert_models(py, out_root, selected=None):
    """Convert each CT2 model once per venv; return {task: path}."""
    dirs = {}
    for task in tasks.CONVERTERS:
        if selected is not None and task not in selected:
            continue
        out_dir = os.path.join(out_root, task)
        os.makedirs(out_dir, exist_ok=True)
        print(f"[gate] converting {task} with {py}", flush=True)
        subprocess.check_call([py, str(ROOT / "tasks.py"), "convert", task, out_dir])
        dirs[task] = out_dir
    return dirs


def call_worker(py, args, model_dir=None):
    cmd = [py, str(ROOT / "tasks.py"), *args]
    if model_dir is not None:
        cmd += ["--model-dir", model_dir]
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2",
               TOKENIZERS_PARALLELISM="false")
    out = subprocess.check_output(cmd, env=env).decode()
    return json.loads([l for l in out.splitlines() if l.strip()][-1])


def run_task(py, task, limit, device, model_dir=None, compute_type="default"):
    """Run a task in a venv; limit 0 means the full task set."""
    return call_worker(py, ["run", task, "--device", device, "--limit", str(limit),
                            "--compute-type", compute_type], model_dir)


def select_compute_types(base_py, cand_py, task, device, model_dirs):
    resolved = {}
    for label, py in (("baseline", base_py), ("candidate", cand_py)):
        resolved[label] = call_worker(py, ["resolve", task, "--device", device],
                                       model_dirs[label].get(task))
        for requested in ("default", "auto"):
            effective = resolved[label].get(requested)
            if not isinstance(effective, str) or not effective or effective in ("default", "auto"):
                raise ValueError(f"{task}: {label} invalid resolved {requested} type: {effective!r}")
            print(f"[gate] {task}: {label} requested={requested} effective={effective}", flush=True)
    if all(types["auto"] == types["default"] for types in resolved.values()):
        print(f"[gate] {task}: skipping auto; it matches default on both wheels", flush=True)
        return ("default",)
    return ("default", "auto")


def validate_metrics(task, result, label):
    for metric in RULES[task]:
        value = result.get(metric)
        if (isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(
                f"{task}: {label} metric {metric!r} "
                f"is missing or invalid: {value!r}")


def judge(task, base, cand):
    validate_metrics(task, base, "baseline")
    validate_metrics(task, cand, "candidate")
    results = {}
    for metric, (threshold, higher_is_better, relative) in RULES[task].items():
        b, c = base[metric], cand[metric]
        regression = (b - c) if higher_is_better else (c - b)
        limit = threshold * abs(b) if relative else threshold
        results[metric] = MetricResult(b, c, regression > limit, relative)
    return results


def measure_round(base_py, cand_py, task, limit, device, model_dirs, confirmation=False, compute_type="default"):
    """Compare alternating baseline/candidate pairs and judge the medians."""
    samples = {"baseline": [], "candidate": []}
    quality_failed = False
    pairs = CONFIRMATION_PAIRS if confirmation else MEASUREMENT_PAIRS
    for repeat in range(pairs):
        order = ("baseline", "candidate")
        if (repeat + int(confirmation)) % 2:
            order = tuple(reversed(order))
        for label in order:
            print(f"[gate] {task}: {label} measurement {repeat + 1}/{pairs}", flush=True)
            result = run_task(base_py if label == "baseline" else cand_py,
                              task, limit, device,
                              model_dir=model_dirs[label].get(task), compute_type=compute_type)
            samples[label].append(result)
        base, cand = samples["baseline"][-1], samples["candidate"][-1]
        quality_failed |= any(result.failed for result in judge(task, base, cand).values()
                              if not result.performance)

    medians = {}
    for label, results in samples.items():
        medians[label] = {
            metric: statistics.median(result[metric] for result in results)
            for metric in RULES[task]
        }
        print(f"[gate] {task}: {label} measurements={results}")
    results = judge(task, medians["baseline"], medians["candidate"])
    for metric, result in results.items():
        print(f"  {task}.{metric} median: {result.baseline:.4f} -> {result.candidate:.4f} "
              f"({result.candidate - result.baseline:+.4f}) {'FAIL' if result.failed else 'ok'}")
    performance_failures = {metric for metric, result in results.items()
                            if result.performance and result.failed}
    return quality_failed, performance_failures


def evaluate_task(base_py, cand_py, task, limit, device, model_dirs, compute_type="default"):
    quality_failed, performance_failures = measure_round(
        base_py, cand_py, task, limit, device, model_dirs, compute_type=compute_type)
    if performance_failures:
        print(f"[gate] {task}: confirming performance regression", flush=True)
        confirmation_quality_failed, confirmed = measure_round(
            base_py, cand_py, task, limit, device, model_dirs, confirmation=True, compute_type=compute_type)
        quality_failed |= confirmation_quality_failed
        performance_failures &= confirmed
        print(f"[gate] {task}: performance regression "
              f"{'confirmed' if performance_failures else 'not confirmed'}")
    return quality_failed or bool(performance_failures)


def main():
    global MEASUREMENT_PAIRS
    p = argparse.ArgumentParser()
    candidate = p.add_mutually_exclusive_group()
    candidate.add_argument("--candidate-wheel", default="ctranslate2",
                   help="pip spec or wheel path (defaults to PyPI = self-test)")
    candidate.add_argument("--candidate-wheel-pattern",
                           help="glob matching exactly one candidate wheel")
    p.add_argument("--limit", type=int, default=50, help="0 = full task set")
    p.add_argument("--bleu-limit", type=int, default=500,
                   help="number of translation sentences (default: 500; overrides --limit)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--task", action="append", choices=list(RULES),
                   help="run only this task (repeatable; default: all tasks)")
    p.add_argument("--aa", action="store_true",
                   help="A/A test: use the candidate wheel as the baseline too, so every "
                        "difference is noise")
    p.add_argument("--pairs", type=int, default=MEASUREMENT_PAIRS,
                   help="baseline/candidate measurement pairs per task (default: %(default)s)")
    args = p.parse_args()
    if args.pairs < 1:
        p.error("--pairs must be positive")
    MEASUREMENT_PAIRS = args.pairs
    if args.bleu_limit < 1:
        p.error("--bleu-limit must be positive")
    if args.candidate_wheel_pattern:
        wheels = glob.glob(args.candidate_wheel_pattern)
        if len(wheels) != 1:
            p.error(f"Expected exactly one candidate wheel, found {len(wheels)}: {wheels}")
        args.candidate_wheel = str(pathlib.Path(wheels[0]).resolve())

    baseline_spec = args.candidate_wheel if args.aa else f"ctranslate2=={latest_version()}"
    print(f"[gate] baseline={baseline_spec} candidate={args.candidate_wheel}")

    with tempfile.TemporaryDirectory(prefix="release-gate-") as tmp:
        print("[gate] creating baseline venv")
        base_py = make_venv(os.path.join(tmp, "baseline"), baseline_spec)
        print("[gate] creating candidate venv")
        cand_py = make_venv(os.path.join(tmp, "candidate"), args.candidate_wheel)

        selected = args.task or list(RULES)
        model_dirs = {
            "baseline": convert_models(base_py, os.path.join(tmp, "baseline-models"), selected),
            "candidate": convert_models(cand_py, os.path.join(tmp, "candidate-models"), selected),
        }

        failed = False
        for task in selected:
            task_limit = args.bleu_limit if task == "opus_bleu" else args.limit
            for compute_type in select_compute_types(base_py, cand_py, task, args.device, model_dirs):
                print(f"[gate] {task}: compute_type={compute_type}", flush=True)
                failed |= evaluate_task(base_py, cand_py, task, task_limit,
                                        args.device, model_dirs, compute_type=compute_type)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
