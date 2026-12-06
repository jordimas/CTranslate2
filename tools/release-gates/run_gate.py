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
    "t5gemma_generation": {
        "tokens_per_sec": (0.10, True, True),
    },
    "gemma_generation": {
        "tokens_per_sec": (0.10, True, True),
    },
}


# Reported next to the judged metrics but never fail the gate (lower is better).
INFO_METRICS = ("peak_rss_mb",)
SUMMARY_ROWS = []
# Extra environment variables per venv python, set with --baseline-env / --candidate-env.
EXTRA_ENV = {}

MetricResult = namedtuple("MetricResult", "baseline candidate failed performance")

MEASUREMENT_PAIRS = 3
CONFIRMATION_PAIRS = 5


def latest_version(pkg="ctranslate2"):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=30) as r:
        return json.load(r)["info"]["version"]


def make_venv(path, ct2_spec):
    venv.EnvBuilder(with_pip=True, clear=True).create(path)
    if sys.platform == "win32":
        py = os.path.join(path, "Scripts", "python.exe")
    else:
        py = os.path.join(path, "bin", "python")
    subprocess.check_call([py, "-m", "pip", "install", "-q", "-U", "pip"])
    subprocess.check_call([py, "-m", "pip", "install", "-q", ct2_spec,
                           "-r", str(ROOT / "requirements.txt")])
    return py


def convert_models(py, out_root):
    """Convert each CT2 model once per venv; return {task: path}."""
    dirs = {}
    for task in tasks.CONVERTERS:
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
               TOKENIZERS_PARALLELISM="false", **EXTRA_ENV.get(py, {}))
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
    for metric in INFO_METRICS:
        values = {label: [r[metric] for r in samples[label] if isinstance(r.get(metric), (int, float))]
                  for label in samples}
        if values["baseline"] and values["candidate"]:
            for label in values:
                medians[label][metric] = statistics.median(values[label])
            print(f"  {task}.{metric} median (informational): "
                  f"{medians['baseline'][metric]:.2f} -> {medians['candidate'][metric]:.2f}")
    for metric, base in medians["baseline"].items():
        SUMMARY_ROWS.append({
            "task": task, "compute": compute_type, "metric": metric,
            "phase": "confirmation" if confirmation else "initial",
            "baseline_compute": samples["baseline"][0].get("compute_type", compute_type),
            "candidate_compute": samples["candidate"][0].get("compute_type", compute_type),
            "baseline": base, "candidate": medians["candidate"][metric],
        })
    performance_failures = {metric for metric, result in results.items()
                            if result.performance and result.failed}
    return quality_failed, performance_failures


def parse_env(items):
    env = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {item!r}")
        env[key] = value
    return env


def allocator_label(base_allocator, cache_mb):
    if cache_mb <= 0:
        return f"{base_allocator} (cache off)"
    return f"CachingAllocator over {base_allocator} ({cache_mb} MiB after load)"


def write_step_summary(baseline, candidate, allocators=None):
    """Print all medians as markdown and append them to the GitHub step summary."""
    base_heading, cand_heading = "Baseline", "Candidate"
    if allocators:
        base_heading += f" · {allocators['baseline']}"
        cand_heading += f" · {allocators['candidate']}"
    lines = [f"### Release gate: {os.path.basename(str(candidate))}", "",
             f"Baseline: `{baseline}`  ", f"Candidate: `{candidate}`", "",
             f"| Task | Compute | Round | Metric | {base_heading} | {cand_heading} | Change |",
             "| --- | --- | --- | --- | ---: | ---: | ---: |"]
    for row in SUMMARY_ROWS:
        base, cand = row["baseline"], row["candidate"]
        change = f"{(cand / base - 1) * 100:+.1f}%" if base else "n/a"
        lines.append(f"| {row['task']} | {row['compute']} | {row['phase']} | {row['metric']} "
                     f"| {base:.3f} | {cand:.3f} | {change} |")
    text = "\n".join(lines) + "\n"
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)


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
    p = argparse.ArgumentParser()
    candidate = p.add_mutually_exclusive_group()
    candidate.add_argument("--candidate-wheel", default="ctranslate2",
                   help="pip spec or wheel path (defaults to PyPI = self-test)")
    candidate.add_argument("--candidate-wheel-pattern",
                           help="glob matching exactly one candidate wheel")
    p.add_argument("--baseline-wheel",
                   help="pip spec or wheel path for the baseline (default: latest PyPI release)")
    p.add_argument("--baseline-env", action="append", metavar="KEY=VALUE",
                   help="environment variable set only for baseline runs (repeatable)")
    p.add_argument("--candidate-env", action="append", metavar="KEY=VALUE",
                   help="environment variable set only for candidate runs (repeatable)")
    p.add_argument("--allocator-report", type=pathlib.Path, metavar="FILE",
                   help="write JSON for the same-wheel CPU allocator comparison")
    p.add_argument("--cpu-base-allocator", choices=("MklAllocator", "AlignedAllocator"),
                   help="CPU base allocator compiled into the wheel used for both runs")
    p.add_argument("--limit", type=int, default=50, help="0 = full task set")
    p.add_argument("--bleu-limit", type=int, default=500,
                   help="number of translation sentences (default: 500; overrides --limit)")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.bleu_limit < 1:
        p.error("--bleu-limit must be positive")
    if args.candidate_wheel_pattern:
        wheels = glob.glob(args.candidate_wheel_pattern)
        if len(wheels) != 1:
            p.error(f"Expected exactly one candidate wheel, found {len(wheels)}: {wheels}")
        args.candidate_wheel = str(pathlib.Path(wheels[0]).resolve())

    base_env = parse_env(args.baseline_env)
    cand_env = parse_env(args.candidate_env)
    allocators = None
    if args.allocator_report:
        if args.device != "cpu" or not args.cpu_base_allocator:
            p.error("--allocator-report requires --device cpu and --cpu-base-allocator")
        if not args.baseline_wheel or pathlib.Path(args.baseline_wheel).resolve() != pathlib.Path(args.candidate_wheel).resolve():
            p.error("--allocator-report requires the same baseline and candidate wheel")
        allocators = {}
        for label, env in (("baseline", base_env), ("candidate", cand_env)):
            try:
                cache_mb = int(env["CT2_CPU_ALLOCATOR_CACHE_MB"])
            except (KeyError, ValueError):
                p.error(f"--allocator-report requires an explicit integer {label} CT2_CPU_ALLOCATOR_CACHE_MB")
            allocators[label] = allocator_label(args.cpu_base_allocator, cache_mb)

    baseline_spec = args.baseline_wheel or f"ctranslate2=={latest_version()}"
    print(f"[gate] baseline={baseline_spec} candidate={args.candidate_wheel}")

    with tempfile.TemporaryDirectory(prefix="release-gate-") as tmp:
        print("[gate] creating baseline venv")
        base_py = make_venv(os.path.join(tmp, "baseline"), baseline_spec)
        print("[gate] creating candidate venv")
        cand_py = make_venv(os.path.join(tmp, "candidate"), args.candidate_wheel)

        EXTRA_ENV[base_py] = base_env
        EXTRA_ENV[cand_py] = cand_env
        print(f"[gate] baseline env={EXTRA_ENV[base_py]} candidate env={EXTRA_ENV[cand_py]}")

        model_dirs = {
            "baseline": convert_models(base_py, os.path.join(tmp, "baseline-models")),
            "candidate": convert_models(cand_py, os.path.join(tmp, "candidate-models")),
        }

        failed = False
        for task in RULES:
            task_limit = args.bleu_limit if task == "opus_bleu" else args.limit
            for compute_type in select_compute_types(base_py, cand_py, task, args.device, model_dirs):
                print(f"[gate] {task}: compute_type={compute_type}", flush=True)
                failed |= evaluate_task(base_py, cand_py, task, task_limit,
                                        args.device, model_dirs, compute_type=compute_type)

    write_step_summary(baseline_spec, args.candidate_wheel, allocators)
    if args.allocator_report:
        arch = platform.machine().lower()
        arch = {"amd64": "x86-64", "x86_64": "x86-64", "aarch64": "ARM64", "arm64": "ARM64"}.get(arch, arch)
        report = {"platform": f"{platform.system()} {arch}", "wheel": pathlib.Path(args.candidate_wheel).name,
                  "allocators": allocators, "passed": not failed, "metrics": SUMMARY_ROWS}
        args.allocator_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
