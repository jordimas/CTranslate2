#!/usr/bin/env bash
# End-to-end GPTQModel AWQ check on a CUDA machine (compute capability >= 7.5).
# Usage, from the repository root: gptqmodel_test/run_gpu.sh WORK_DIR [HF_REPO]
#   HF_REPO defaults to Qwen/Qwen3-0.6B. Any model runs the CT2 translation evaluation.
#   Translation results update gptqmodel_test_plan_results.html.
#   Name restoring covers Qwen2, Qwen3 and Llama only.
# The active environment needs a CUDA build of CTranslate2 (C++ library and Python package) and:
#   pip install 'torch>=2.15' gptqmodel==7.15.0 'transformers>=5.26' accelerate sacrebleu
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
work=${1:?usage: run_gpu.sh WORK_DIR [HF_REPO]}
repo=${2:-Qwen/Qwen3-0.6B}
src="$work/${repo##*/}"
mkdir -p "$src"
python -c 'from huggingface_hub import snapshot_download as s; import sys; s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])' "$repo" "$src/source"
status=0
for fmt in gemm gemv; do
  if [ ! -d "$src/awq-$fmt" ] && ! python "$scripts/quantize.py" "$src/source" "$src/awq-$fmt" "$fmt"; then
    status=1
    continue
  fi
  rm -rf "$src/fixed-$fmt" "$src/ct2-$fmt" "$src/ct2-asis-$fmt"
  echo "== $fmt: convert as saved"
  python "$scripts/convert.py" --model "$src/awq-$fmt" --output_dir "$src/ct2-asis-$fmt" > "$src/convert-asis-$fmt.log" 2>&1 || echo "conversion failed"
  echo "missing or unexpected weight lines: $(grep -E '\| (MISSING|UNEXPECTED)' "$src/convert-asis-$fmt.log" | grep -vc qzeros_format || true)"
  echo "== $fmt: convert with names restored and compare"
  if ! python "$scripts/rename.py" "$src/awq-$fmt" "$src/fixed-$fmt" float16 ||
     ! python "$scripts/convert.py" --model "$src/fixed-$fmt" --output_dir "$src/ct2-$fmt" ||
     ! python "$scripts/compare.py" "$src/source" "$src/awq-$fmt" "$src/ct2-$fmt" cuda; then
    status=1
  fi
done

python "$scripts/benchmark_cuda.py" "$work" "$repo" || status=1
if [ "$repo" = Qwen/Qwen3-0.6B ]; then
  output="$scripts/results_cuda/${repo##*/}"
  mkdir -p "$output"
  for pair in hf:source gptqmodel:awq-gemm; do
    engine=${pair%:*}
    DEVICE=cuda python "$scripts/translate.py" "$engine" "$src/${pair#*:}" "$src/source" "$output/$engine.json" || status=1
    python "$scripts/results.py" cuda
  done
fi
exit "$status"
