"""Run the same CPU attention wheel benchmark in CI and on local machines."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path,
                        help="Reuse the audio and model revisions from a CI benchmark artifact.")
    parser.add_argument("--user-threads", type=int,
                        help="Use the application's CPU thread count (0 for faster-whisper's default) "
                             "and leave the backend's thread settings unchanged.")
    args = parser.parse_args()
    if args.user_threads is not None and args.user_threads < 0:
        parser.error("--user-threads must be non-negative")

    gate_dir = Path(__file__).resolve().parent
    wheels = list(Path("candidate-wheels").glob("*-cp312-cp312-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one CPython 3.12 wheel, found {wheels}")

    audio_name = "librispeech-60s.f32"
    reference = None
    if args.inputs_dir is not None:
        reference = json.loads((args.inputs_dir / "environment.json").read_text(encoding="utf-8"))
        audio_bytes = (args.inputs_dir / audio_name).read_bytes()
        if hashlib.sha256(audio_bytes).hexdigest() != reference["audio_sha256"]:
            raise RuntimeError("Reference audio SHA-256 does not match environment.json")
        if len(audio_bytes) != 60 * 16000 * 4:
            raise RuntimeError("Expected 60 seconds of mono 16 kHz float32 reference audio")

    # faster-whisper 1.0.2 imports requests without declaring it.
    dependencies = ("faster-whisper", "requests", "datasets", "soundfile")
    requirements = [
        line
        for line in (gate_dir / "requirements.txt").read_text().splitlines()
        if line.partition("==")[0] in dependencies
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", str(wheels[0]), *requirements], check=True)

    from huggingface_hub import model_info, snapshot_download

    results = Path("attention-results")
    results.mkdir(exist_ok=True)
    audio_path = results / audio_name
    if reference is None:
        import numpy as np
        from tasks import _load_librispeech

        samples = _load_librispeech(limit=20)
        if any(rate != 16000 or audio.ndim != 1 for audio, rate, _ in samples):
            raise RuntimeError("Expected mono 16 kHz LibriSpeech audio")
        audio = np.concatenate([audio for audio, _, _ in samples])[:60 * 16000]
        if len(audio) != 60 * 16000:
            raise RuntimeError("Expected at least 60 seconds of LibriSpeech audio")
        audio_bytes = audio.astype("<f4").tobytes()
    audio_path.write_bytes(audio_bytes)

    model_names = ("medium", "large-v3")
    repos = [f"Systran/faster-whisper-{model}" for model in model_names]
    revisions = {repo: (model_info(repo).sha if reference is None
                        else reference["model_revisions"][repo]) for repo in repos}
    model_key = hashlib.sha256(json.dumps(revisions, sort_keys=True).encode()).hexdigest()
    models = Path("attention-models") / model_key
    for model, repo in zip(model_names, repos):
        snapshot_download(
            repo,
            revision=revisions[repo],
            local_dir=models / model,
            allow_patterns=["config.json", "preprocessor_config.json", "model.bin",
                            "tokenizer.json", "vocabulary.*"],
        )

    with wheels[0].open("rb") as wheel:
        wheel_hash = hashlib.file_digest(wheel, "sha256").hexdigest()
    user_profile = args.user_threads is not None
    threads = args.user_threads if user_profile else 2
    thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    benchmark_env = dict(os.environ, CT2_VERBOSE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    if not user_profile:
        benchmark_env.update({name: str(threads) for name in thread_vars})
    metadata = {
        "commit": os.environ.get("GITHUB_SHA"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "wheel": wheels[0].name,
        "wheel_sha256": wheel_hash,
        "model_revisions": revisions,
        "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
        "profile": "user" if user_profile else "ci",
        "cpu_threads": threads,
        "benchmark_environment": {name: benchmark_env.get(name)
                                  for name in (*thread_vars, "CT2_USE_MKL", "CT2_FORCE_CPU_ISA")},
        "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
    }
    (results / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(gate_dir.parent / "benchmark_encoder_fuse.py"),
         "--models", *model_names, "--models-dir", str(models),
         "--audio", str(audio_path), "--duration", "60", "--language", "en",
         "--beam-size", "5", "--threads", str(threads), "--runs", "4",
         "--output", str(results / "results.json")],
        check=True, env=benchmark_env,
    )


if __name__ == "__main__":
    main()
