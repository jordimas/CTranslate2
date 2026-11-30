"""Run the Whisper portion of the CPU attention test plan on a CI wheel."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def main():
    gate_dir = Path(__file__).resolve().parent
    wheels = list(Path("candidate-wheels").glob("*-cp312-cp312-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one CPython 3.12 wheel, found {wheels}")

    dependencies = ("faster-whisper", "datasets", "soundfile")
    requirements = [
        line
        for line in (gate_dir / "requirements.txt").read_text().splitlines()
        if line.partition("==")[0] in dependencies
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", str(wheels[0]), *requirements], check=True)

    import numpy as np
    from huggingface_hub import model_info, snapshot_download

    from tasks import _load_librispeech

    results = Path("attention-results")
    models = Path("attention-models")
    audio_path = results / "librispeech-60s.f32"
    samples = _load_librispeech(limit=20)
    if any(rate != 16000 or audio.ndim != 1 for audio, rate, _ in samples):
        raise RuntimeError("Expected mono 16 kHz LibriSpeech audio")
    audio = np.concatenate([audio for audio, _, _ in samples])[:60 * 16000]
    if len(audio) != 60 * 16000:
        raise RuntimeError("Expected at least 60 seconds of LibriSpeech audio")
    audio.astype("<f4").tofile(audio_path)

    revisions = {}
    for model in ("medium", "large-v3"):
        repo = f"Systran/faster-whisper-{model}"
        revisions[repo] = model_info(repo).sha
        snapshot_download(
            repo,
            revision=revisions[repo],
            local_dir=models / model,
            allow_patterns=["config.json", "preprocessor_config.json", "model.bin",
                            "tokenizer.json", "vocabulary.*"],
        )

    with wheels[0].open("rb") as wheel:
        wheel_hash = hashlib.file_digest(wheel, "sha256").hexdigest()
    metadata = {
        "commit": os.environ.get("GITHUB_SHA"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "wheel": wheels[0].name,
        "wheel_sha256": wheel_hash,
        "model_revisions": revisions,
        "audio_sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(),
        "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
    }
    (results / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(gate_dir.parent / "benchmark_encoder_fuse.py"),
         "--models", "medium", "large-v3", "--models-dir", str(models),
         "--audio", str(audio_path), "--duration", "60", "--language", "en",
         "--beam-size", "5", "--threads", "2", "--runs", "4",
         "--output", str(results / "results.json")],
        check=True,
    )


if __name__ == "__main__":
    main()
