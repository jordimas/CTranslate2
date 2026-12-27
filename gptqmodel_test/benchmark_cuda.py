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


def benchmark(model_dir, master_lib_dir=None, device="cuda"):
    source = model_dir / "source"
    if not (source / "config.json").is_file():
        print(f"{model_dir.name}: source checkpoint unavailable", flush=True)
        return False

    output = ROOT / f"results_{device}" / model_dir.name
    output.mkdir(parents=True, exist_ok=True)
    int8 = model_dir / "ct2-translation-int8"
    awq_path = model_dir / "converted-gemm.path"
    awq = Path(awq_path.read_text().strip()).resolve() if awq_path.is_file() else model_dir / "ct2-gemm"
    # The HIP build of CTranslate2 names its GPU device "cuda".
    env = dict(os.environ, DEVICE="cuda" if device == "rocm" else device)
    engines = (("ct2-int8", int8), ("ct2-awq", awq))
    if master_lib_dir:
        libraries = [str(master_lib_dir)]
        if env.get("LD_LIBRARY_PATH"):
            libraries.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libraries)
        engines = (("ct2-master-awq", awq),)
    success = True
    for engine, checkpoint in engines:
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
        if run(args, model_dir / f"translation-{engine}.log", env=env):
            subprocess.run([sys.executable, ROOT / "results.py"], check=True)
        else:
            success = False
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("repos", nargs="*", help="Defaults to all checkpoints in section A")
    parser.add_argument("--master-lib-dir", type=Path, help="Run the AWQ baseline with the CUDA library from master")
    parser.add_argument("--device", choices=("cuda", "cpu", "rocm"), default="cuda")
    args = parser.parse_args()
    if args.device != "cuda" and args.master_lib_dir:
        parser.error("master has AWQ support on CUDA only")
    repos = args.repos or supported_repos()
    master_lib_dir = args.master_lib_dir.resolve() if args.master_lib_dir else None
    if master_lib_dir and not (master_lib_dir / "libctranslate2.so.4").is_file():
        parser.error(f"No CTranslate2 library in {master_lib_dir}")
    results = [benchmark(args.work_dir.resolve() / repo.rsplit("/", 1)[-1], master_lib_dir, args.device)
               for repo in repos]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
