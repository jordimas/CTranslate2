"""Compare two ROCm AWQ builds on prepared translation checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from benchmark_cuda import ROOT, supported_repos

OUTPUT = ROOT / "results_rocm_trials"
# Cycle execution order so each variant runs first, second and last once.
VARIANTS = ("baseline", "optimized", "int8")
ROUNDS = 3


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(model, variant, library, destination):
    engine = "ct2-int8" if variant == "int8" else "ct2-awq"
    checkpoint = model / ("ct2-translation-int8" if variant == "int8" else "ct2-gemm")
    env = dict(os.environ, DEVICE="cuda")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(library), env.get("LD_LIBRARY_PATH")]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        result = Path(tmp) / "result.json"
        subprocess.run([sys.executable, ROOT / "translate.py", engine, checkpoint,
                        model / "source", result], env=env, check=True)
        data = json.loads(result.read_text())
        if any(len(data[key]) != 200 for key in ("hypotheses", "sources", "references")):
            raise ValueError(f"Incomplete translation set for {model.name} {variant}")
        result.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("baseline_lib", type=Path)
    parser.add_argument("optimized_lib", type=Path)
    args = parser.parse_args()
    libraries = {"baseline": args.baseline_lib.resolve(), "optimized": args.optimized_lib.resolve()}
    hashes = {name: digest(path / "libctranslate2.so.4") for name, path in libraries.items()}
    if hashes["baseline"] == hashes["optimized"]:
        parser.error("The baseline and optimized libraries are identical")
    models = [args.work_dir.resolve() / repo.split("/")[-1] for repo in supported_repos()]
    models = [m for m in models if (m / "ct2-gemm/model.bin").is_file()
              and (m / "ct2-translation-int8/model.bin").is_file()]
    if not models:
        parser.error("No paired ROCm checkpoints found")
    OUTPUT.mkdir(exist_ok=True)
    manifest = OUTPUT / "manifest.json"
    setup = {"libraries": hashes, "models": [m.name for m in models], "rounds": ROUNDS}
    if manifest.exists() and json.loads(manifest.read_text()) != setup:
        parser.error("Archive the previous trial directory before changing builds or models")
    manifest.write_text(json.dumps(setup, indent=2) + "\n")
    for model in models:
        for i in range(ROUNDS):
            for variant in VARIANTS[i:] + VARIANTS[:i]:
                path = OUTPUT / model.name / str(i + 1) / f"{variant}.json"
                if path.exists():
                    continue
                print(f"{model.name} round {i+1} {variant}", flush=True)
                run(model, variant, libraries.get(variant, libraries["optimized"]), path)
                subprocess.run([sys.executable, ROOT / "results.py"], check=True)


if __name__ == "__main__":
    main()
