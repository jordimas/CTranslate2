# oneDNN CPU AWQ experiment

This opt-in experiment runs AutoAWQ GEMM projections with unsigned 4-bit weights, group size 128, packed zero points and per-row signed INT8 activations. CTranslate2 unpacks the column permutation once when loading the checkpoint. oneDNN handles grouped scales and zero points and returns FP32. The default build and the existing INT8 execution path are unchanged.

The benchmark converter handles only the three architectures in `prompts.py`. To fit the available RAM it quantizes both the embedding table and the output head to INT8 in both variants. It uses numeric strings for the vocabulary so token IDs can be submitted without tokenization during timing. These are CPU benchmark artifacts.

## Build

Use oneDNN 3.15 with MATMUL enabled. The normal wheel build restricts the set of primitives. From the CTranslate2 checkout, set DNNL_SRC to the unpacked oneDNN source directory and run

```bash
prefix=$PWD/build/dolly/local
cmake -S "$DNNL_SRC" -B build/dolly-dnnl -DCMAKE_BUILD_TYPE=Release \
  -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_BUILD_TESTS=OFF -DONEDNN_BUILD_GRAPH=OFF \
  -DONEDNN_ENABLE_WORKLOAD=INFERENCE '-DONEDNN_ENABLE_PRIMITIVE=MATMUL;REORDER;CONVOLUTION' \
  -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build build/dolly-dnnl -j8
cmake --install build/dolly-dnnl
cmake -S . -B build/dolly -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$prefix" -DWITH_MKL=OFF \
  -DWITH_DNNL=ON -DOPENMP_RUNTIME=COMP -DCT2_EXPERIMENTAL_AWQ_CPU=ON -DBUILD_TESTS=ON
cmake --build build/dolly -j4
cmake --install build/dolly --prefix "$prefix"
export LD_LIBRARY_PATH="$PWD/build/dolly:$prefix/lib:$prefix/lib64:${LD_LIBRARY_PATH:-}"
ONEDNN_VERBOSE=1 build/dolly/tests/ctranslate2_test tests/data --gtest_filter=AwqCpuTest.*
OMP_NUM_THREADS=4 build/dolly/tests/ctranslate2_test tests/data
CTRANSLATE2_ROOT="$prefix" CMAKE_BUILD_PARALLEL_LEVEL=3 python -m pip install ./python
```

Verify that oneDNN verbose output identifies s8 × u4 → f32 and the expected optimized implementation. On the Ryzen AI Max+ PRO 395 the implementation was `brg_matmul:avx512_core_vnni`. Disable verbose output in timed runs.

## Workload

Use a disk-backed directory for checkpoints and conversions. Allow about 110 GB. Install numpy, jinja2, tokenizers and huggingface_hub in the benchmark environment. The following commands use the revisions in `prompts.py`. The four dense Llama shard hashes match Meta's revision `0e9e39f249a16976918f6564b8830bc894c89659`.

```bash
mkdir -p build/awq-models build/awq-results
PYTHONPATH=tools/awq_cpu python - <<'PY'
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from prompts import DOLLY, MODELS
import shutil
root = Path("build/awq-models")
path = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl",
                       repo_type="dataset", revision=DOLLY)
shutil.copyfile(path, root/"dolly.jsonl")
for model, pair in MODELS.items():
    for i, (repo, revision) in enumerate(pair):
        name = repo.split("/")[-1]
        snapshot_download(repo, revision=revision, local_dir=root/name,
                          allow_patterns=["*.json", "*.safetensors"], max_workers=1)
PY
python tools/awq_cpu/prompts.py build/awq-models
cp build/awq-models/prompts.jsonl build/awq-results/
PYTHONPATH=tools/awq_cpu python - <<'PY'
from pathlib import Path
from prompts import MODELS
from convert import convert
root = Path("build/awq-models")
for model, pair in MODELS.items():
    config = root/pair[0][0].split("/")[-1]
    for (repo, _), fmt in zip(pair, ("awq", "int8")):
        convert(root/repo.split("/")[-1], config, root/f"{model}-{fmt}", fmt=="awq")
PY
export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072
ulimit -v 14680064
for model in qwen3 qwen2 llama; do
  for fmt in awq int8; do
    taskset -c 0-31:2 python tools/awq_cpu/bench.py "build/awq-models/$model-$fmt" \
      build/awq-results/prompts.jsonl "$model" "$fmt" >"build/awq-results/$model-$fmt.jsonl"
  done
done
python tools/awq_cpu/report.py build/awq-results
```

The CPU affinity above selects one logical CPU per core on the test host. Check the topology on other machines.

Dolly row indices are zero-based. Seed 2026 determines selection and burst order. The same 96 rows fall within their assigned length bands for all tokenizers. Each checkpoint stays resident for both batch sizes. One synchronous batch has a common submission time and a common completion time. First-token times come from individual callbacks. Stop tokens count toward generated length.

Each combination of model, precision, batch size, and length band has a cumulative 60-second budget. At the deadline the callback stops generation at the next token boundary. Prefill or the final decoding step can overrun the deadline. The raw file includes this time and partial IDs. Throughput counts only completed requests and their tokens over the capped elapsed time, counting each batch once. TTFT includes any first token observed within the budget. Completion percentiles and output lengths exclude timed-out requests. Rows never submitted are absent from the request log. Peak RSS is the process high-water mark including loading. The paired table compares common completed prompts only. Different precisions can generate different IDs and lengths.

AI disclosure: Codex implemented the prototype and benchmark tools and ran the local checks.
