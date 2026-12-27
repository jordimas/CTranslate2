#!/usr/bin/env bash
# End-to-end GPTQModel AWQ check on a CUDA machine (compute capability >= 7.5).
# Usage: run_gpu.sh WORK_DIR
# The active environment needs a CUDA build of CTranslate2 and:
#   pip install 'torch>=2.15' gptqmodel==7.15.0 'transformers>=5.26' accelerate
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
work=${1:?usage: run_gpu.sh WORK_DIR}
mkdir -p "$work"
python -c 'from huggingface_hub import snapshot_download as s; import sys; s("Qwen/Qwen2.5-0.5B-Instruct", local_dir=sys.argv[1], allow_patterns=["*.json","*.safetensors","*.txt"])' "$work/source"
for fmt in gemm gemv; do
  [ -d "$work/awq-$fmt" ] || python "$scripts/quantize.py" "$work/source" "$work/awq-$fmt" "$fmt"  # run from the repository root
  rm -rf "$work/fixed-$fmt" "$work/ct2-$fmt"
  python "$scripts/rename.py" "$work/awq-$fmt" "$work/fixed-$fmt" float16
  python "$scripts/convert.py" --model "$work/fixed-$fmt" --output_dir "$work/ct2-$fmt"
  echo "== $fmt"
  python "$scripts/compare.py" "$work/source" "$work/awq-$fmt" "$work/ct2-$fmt" cuda
done
