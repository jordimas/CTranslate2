"""Benchmark CT2 INT8 and AWQ for the prepared checkpoints in section A."""
import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def supported_repos():
    plan = (ROOT / "gptqmodel_test_plan.md").read_text()
    section = plan.split("\n## A.", 1)[1].split("\n## B.", 1)[0]
    return [
        row.split("|")[4].strip()
        for row in section.splitlines()
        if row.startswith("|") and "/" in row.split("|")[4]
    ]


def run(args, log, env=None):
    with log.open("w") as output:
        result = subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        print(f"Failed, see {log}", flush=True)
    return result.returncode == 0


def benchmark(model_dir):
    source = model_dir / "source"
    if not (source / "config.json").is_file():
        print(f"{model_dir.name}: source checkpoint unavailable", flush=True)
        return False

    output = ROOT / "results_cuda" / model_dir.name
    output.mkdir(parents=True, exist_ok=True)
    int8 = model_dir / "ct2-translation-int8"
    awq_path = model_dir / "converted-gemm.path"
    awq = Path(awq_path.read_text().strip()).resolve() if awq_path.is_file() else model_dir / "ct2-gemm"
    success = True
    for engine, checkpoint in (("ct2-int8", int8), ("ct2-awq", awq)):
        destination = output / f"{engine}.json"
        if destination.is_file():
            continue
        print(f"{model_dir.name} {engine}", flush=True)
        if engine == "ct2-int8" and not (int8 / "config.json").is_file():
            args = ["ct2-transformers-converter", "--model", source, "--output_dir", int8,
                    "--quantization", "int8", "--force"]
            if not run(args, model_dir / "translation-convert-int8.log"):
                success = False
                continue
        if not (checkpoint / "config.json").is_file():
            print(f"{model_dir.name}: {engine} checkpoint unavailable", flush=True)
            success = False
            continue
        args = [sys.executable, ROOT / "translate.py", engine, checkpoint, source, destination]
        if run(args, model_dir / f"translation-{engine}.log", env=dict(os.environ, DEVICE="cuda")):
            subprocess.run([sys.executable, ROOT / "results.py", "cuda"], check=True)
        else:
            success = False
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("repos", nargs="*", help="Defaults to all checkpoints in section A")
    args = parser.parse_args()
    repos = args.repos or supported_repos()
    results = [benchmark(args.work_dir.resolve() / repo.rsplit("/", 1)[-1]) for repo in repos]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
