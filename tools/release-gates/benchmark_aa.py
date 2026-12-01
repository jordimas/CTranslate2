"""A/A benchmark: the same wheel against itself, to measure the noise floor.

Whisper medium and large-v3 transcribe 60 s of LibriSpeech. Both sides (A1 and A2)
run the identical wheel with identical settings, in alternating order and in a fresh
process per measurement (one untimed warm-up, one timed run). Any difference between
the sides is noise, and any transcript difference means the build is nondeterministic.

Example, with the candidate wheel in candidate-wheels/:

    python tools/release-gates/benchmark_aa.py --aa on --runs 12
"""

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

SAMPLE_RATE = 16000
AUDIO_SECONDS = 60
MODELS = ("medium", "large-v3")
COMPUTE_TYPES = {"cpu": ("float32", "int8_float32"), "cuda": ("float16", "int8_float16")}
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def worker(args):
    import numpy as np
    from faster_whisper import WhisperModel

    audio = np.fromfile(args.audio, dtype=np.float32)[:AUDIO_SECONDS * SAMPLE_RATE]
    model = WhisperModel(args.model_path, device=args.device, compute_type=args.compute_type,
                         cpu_threads=args.threads)

    def transcribe():
        segments, _ = model.transcribe(audio, language="en", beam_size=5, temperature=0.0)
        return " ".join(segment.text.strip() for segment in segments)

    transcribe()  # Warm-up.
    start = time.perf_counter()
    text = transcribe()
    print(json.dumps({"seconds": time.perf_counter() - start, "text": text}))


def run_worker(args, model_path, compute_type, env):
    command = [sys.executable, os.path.abspath(__file__), "--worker",
               "--model-path", str(model_path), "--compute-type", compute_type,
               "--audio", str(args.audio), "--threads", str(args.threads),
               "--device", args.device]
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def bootstrap_ci(values, resamples=10000, seed=0):
    rng = random.Random(seed)
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(resamples))
    return medians[int(0.025 * resamples)], medians[int(0.975 * resamples) - 1]


def quartiles(values):
    if len(values) < 2:
        return values[0], values[0]
    q = statistics.quantiles(values, n=4, method="inclusive")
    return q[0], q[2]


def cv(values):
    return statistics.stdev(values) / statistics.mean(values) if len(values) > 1 else 0.0


def analyze(pairs, order):
    """pairs: (a1_seconds, a2_seconds) per pair; order[i] is the side that ran first."""
    ratios = [a1 / a2 for a1, a2 in pairs]
    low, high = bootstrap_ci(ratios)
    first = [r for r, side in zip(ratios, order) if side == "A1"]
    second = [r for r, side in zip(ratios, order) if side == "A2"]
    # Latency against execution index exposes thermal throttling or background load.
    timeline = []
    for (a1, a2), side in zip(pairs, order):
        timeline += [a1, a2] if side == "A1" else [a2, a1]
    slope = statistics.linear_regression(range(len(timeline)), timeline).slope if len(timeline) > 1 else 0.0
    q1, q3 = quartiles(ratios)
    return {
        "median_ratio": statistics.median(ratios), "ci95": [low, high],
        "ci_half_width": (high - low) / 2, "min": min(ratios), "max": max(ratios),
        "iqr": [q1, q3], "cv_a1": cv([a for a, _ in pairs]), "cv_a2": cv([b for _, b in pairs]),
        "median_ratio_a1_first": statistics.median(first) if first else None,
        "median_ratio_a2_first": statistics.median(second) if second else None,
        "drift_seconds_per_run": slope, "ratios": ratios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--aa", choices=("on", "off"),
                        help="Value of CT2_CPU_FUSED_ATTENTION for both sides (leave unset to keep the default).")
    parser.add_argument("--runs", type=int, default=12, help="A1/A2 pairs per configuration.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--wheel-pattern", default="candidate-wheels/*-cp312-cp312-*.whl",
                        help="Wheel to install, or an empty string to use the installed ctranslate2.")
    parser.add_argument("--output-dir", type=Path, default=Path("aa-results"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model-path", help=argparse.SUPPRESS)
    parser.add_argument("--compute-type", help=argparse.SUPPRESS)
    parser.add_argument("--audio", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    if args.runs < 2:
        parser.error("--runs must be at least 2")

    gate_dir = Path(__file__).resolve().parent
    wheel = None
    if args.wheel_pattern:
        wheels = sorted(Path().glob(args.wheel_pattern))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected exactly one wheel for {args.wheel_pattern}, found {wheels}")
        wheel = wheels[0]
    # faster-whisper 1.0.2 imports requests without declaring it.
    wanted = ("faster-whisper", "requests", "datasets", "soundfile")
    requirements = [line for line in (gate_dir / "requirements.txt").read_text().splitlines()
                    if line.partition("==")[0] in wanted]
    subprocess.run([sys.executable, "-m", "pip", "install", *([str(wheel)] if wheel else []), *requirements],
                   check=True)

    import numpy as np
    from huggingface_hub import model_info, snapshot_download
    sys.path.insert(0, str(gate_dir))
    from tasks import _load_librispeech

    args.output_dir.mkdir(exist_ok=True)
    samples = _load_librispeech(limit=20)
    if any(rate != SAMPLE_RATE or audio.ndim != 1 for audio, rate, _ in samples):
        raise RuntimeError("Expected mono 16 kHz LibriSpeech audio")
    audio = np.concatenate([audio for audio, _, _ in samples])[:AUDIO_SECONDS * SAMPLE_RATE]
    if len(audio) != AUDIO_SECONDS * SAMPLE_RATE:
        raise RuntimeError(f"Expected at least {AUDIO_SECONDS} seconds of LibriSpeech audio")
    audio_bytes = audio.astype("<f4").tobytes()
    args.audio = args.output_dir / "librispeech-60s.f32"
    args.audio.write_bytes(audio_bytes)

    repos = {model: f"Systran/faster-whisper-{model}" for model in MODELS}
    revisions = {repo: model_info(repo).sha for repo in repos.values()}
    model_paths = {}
    for model, repo in repos.items():
        model_paths[model] = Path(snapshot_download(
            repo, revision=revisions[repo],
            allow_patterns=["config.json", "preprocessor_config.json", "model.bin",
                            "tokenizer.json", "vocabulary.*"]))

    env = dict(os.environ, CT2_VERBOSE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    env.update({name: str(args.threads) for name in THREAD_VARS})
    if args.aa:
        env["CT2_CPU_FUSED_ATTENTION"] = "1" if args.aa == "on" else "0"

    metadata = {
        "commit": os.environ.get("GITHUB_SHA"), "platform": platform.platform(),
        "machine": platform.machine(), "python": platform.python_version(),
        "wheel": wheel.name if wheel else None,
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest() if wheel else None,
        "model_revisions": revisions, "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
        "aa": args.aa, "device": args.device, "threads": args.threads, "runs": args.runs,
        "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
    }
    (args.output_dir / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    results = []
    print(f"{'model':<10} {'compute':<13} {'median A1/A2':>12} {'95% CI':>17} {'CV A1':>7} {'CV A2':>7} "
          f"{'A1 first':>9} {'A2 first':>9} {'text':>7}")
    for model in MODELS:
        for compute_type in COMPUTE_TYPES[args.device]:
            pairs, order, texts = [], [], []
            for i in range(args.runs):
                first = "A1" if i % 2 == 0 else "A2"
                sides = ("A1", "A2") if first == "A1" else ("A2", "A1")
                measured = {side: run_worker(args, model_paths[model], compute_type, env) for side in sides}
                pairs.append((measured["A1"]["seconds"], measured["A2"]["seconds"]))
                order.append(first)
                texts.append(measured["A1"]["text"] == measured["A2"]["text"])
            stats = analyze(pairs, order)
            stats.update(model=model, compute_type=compute_type, pairs=pairs, order=order,
                         text_identical_pairs=sum(texts))
            results.append(stats)
            fmt = lambda v: "-" if v is None else f"{v:.3f}"
            print(f"{model:<10} {compute_type:<13} {stats['median_ratio']:12.3f} "
                  f"[{stats['ci95'][0]:.3f},{stats['ci95'][1]:.3f}] {stats['cv_a1']:7.2%} {stats['cv_a2']:7.2%} "
                  f"{fmt(stats['median_ratio_a1_first']):>9} {fmt(stats['median_ratio_a2_first']):>9} "
                  f"{sum(texts)}/{len(texts):>2}", flush=True)
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    if any(r["text_identical_pairs"] != args.runs for r in results):
        print("Transcripts differ between identical runs: the build is nondeterministic.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
