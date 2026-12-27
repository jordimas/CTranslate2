# GPTQModel AWQ test plan

Goal: decide whether GPTQModel can replace AutoAWQ in `docs/quantization.md`.

Lists taken on 2026-12-27 from the converter on the `awq` branch and from
GPTQModel 7.15.0 (`MODEL_MAP`). A GPTQModel class only means the family is
registered there, not that AWQ quantization of it has been tested.

"Own code" means GPTQModel ships its own implementation of the family. This is
where the tensor renaming seen with Qwen2 comes from, so treat it as a risk.

## Scope

The plan covers 28 of the 29 families that CT2 converts and GPTQModel registers.
The sections group them by whether the CT2 converter accepts AWQ checkpoints.

## A. CT2 converts AWQ checkpoints (6 families)

| Family | GPTQModel class | Own code | Test model | gemm CPU | gemv convert | CUDA gemm / gemv | CT2 fixes needed |
|---|---|---|---|---|---|---|---|
| Qwen2 | Qwen2QModel | yes | Qwen/Qwen2.5-0.5B-Instruct | Fails as saved; passes with names restored | Passes with names restored on 7.15.0 or with explicit GEMV loader on 7.10.0 | 0.0002 / 0.0001 | Shared GEMV loader |
| Qwen3 | Qwen3QModel | yes | Qwen/Qwen3-0.6B | Fails as saved; passes with names restored | Passes with explicit GEMV loader | 0.0002 / 0.0002 | Shared GEMV loader |
| Llama | LlamaQModel | yes | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Fails as saved; passes with names restored | Passes with explicit GEMV loader | 0.0001 / 0.0000 | Shared GEMV loader |
| Phi-3 | Phi3QModel | yes | microsoft/Phi-3-mini-4k-instruct | Not run | Awaiting a checkpoint | Both 7.15.0 CPU exports timed out in layer 0 | Awaiting a GPTQModel AWQ checkpoint |
| Gemma 3 | Gemma3QModel | yes | jordimas/gemma-3-1b-it | Not run | 7.15.0 export timed out at layer 2 on CPU and layer 18 with CUDA BLAS assistance | 0.0001 / awaiting a GEMV export | Handle GPTQModel tensor names during conversion |
| Gemma 4 (dense) | Gemma4UnifiedForConditionalGenerationGPTQ | yes | google/gemma-4-12B-it | Not run | Synthetic packed projection check passed | AWQ GEMM converter fix verified; 7.15.0 CPU export timed out in layer 0 | Validate the pinned GPTQModel checkpoint on CUDA |

The shared GEMV loader issue affects the standard converter with GPTQModel
7.10.0. A Tesla T4 rerun on `e349df39` reused the 7.10.0 exports and
verified that 4-bit GEMM/128 and GEMV/128 both meet the 0.05 nats/token
limit for Qwen2, Qwen3, and TinyLlama. The CUDA padded-group regression
also passed. The native test build used the checkout's local qualification
of `ctranslate2::cuda::get_device_properties()` in `tests/layers_test.cc`.
The original Qwen2 and TinyLlama GEMV failures are recorded below.
The rerun also scored the restored Gemma 3 GEMM export against GPTQModel on
CUDA. That checkpoint was exported with 7.15.0 and scored with the 7.10.0
Torch AWQ backend. The CT2 branch and pinned master builds used CUDA 11.8
and SM 75. The CUDA Python environment used PyTorch 2.14.1+cu126 and
Transformers 5.27.1.

The Gemma 4 benchmark targets the dense 12B Unified checkpoint used in the
[CT2 conversion guide](../docs/guides/transformers.md#gemma-4-text-only).
It has no KV-shared layers. The E2B diagnostic below applies to the earlier
checkpoint choice.

## B. CT2 does not convert AWQ checkpoints yet (22 families)

The first test is that conversion of a GPTQModel AWQ checkpoint stops with a
clear error. Writing a model without its weights, or ignoring the quantization,
is a failure. Where AWQ support is wanted, add it to the converter and then run
the same tests as in A.

| Family | GPTQModel class | Own code | Test model | Result |
|---|---|---|---|---|
| BART | BartQModel | yes | facebook/bart-base | Both 7.15.0 exports require a standalone BartForCausalLM checkpoint |
| Marian | MarianQModel | no | Helsinki-NLP/opus-mt-en-ca | Both 7.15.0 exports require a standalone MarianForCausalLM checkpoint |
| MBART | MBartQModel | no | To choose | Not run |
| Pegasus | PegasusQModel | no | To choose | Not run |
| OPT | OptQModel | yes | facebook/opt-125m | Both smoke exports succeeded. Both conversions exited with a missing weight attribute error and produced no artifact |
| GPTBigCode | GptBigCodeQModel | yes | bigcode/tiny_starcoder_py | Both 7.15.0 CPU exports reached layer 2 and exceeded the 4-minute time limit |
| GPT-2 | GPT2QModel | yes | openai-community/gpt2 | Both 7.15.0 CPU exports reached the first layer and exceeded the 4-minute time limit |
| GPT-J | GptJQModel | yes | To choose | Not run |
| CodeGen | CodeGenQModel | yes | Salesforce/codegen-350M-mono | Both 7.15.0 CPU exports exceeded the 4-minute time limit |
| GPT-NeoX | GPTNeoXQModel | yes | EleutherAI/pythia-160m | Both 7.15.0 CPU exports reached layer 2 and exceeded the 4-minute time limit |
| Whisper | WhisperDecoderQModel | yes | openai/whisper-tiny | Both layouts exported with the repository's audio fixtures. Both conversions exited with a missing weight attribute error and produced no artifact |
| BLOOM | BloomQModel | yes | bigscience/bloom-560m | Both 7.15.0 CPU exports reached layer 1 and exceeded the 4-minute time limit |
| MPT | MptQModel | yes | To choose | Not run |
| Gemma | LlamaQModel | yes | To choose | Not run |
| Gemma 2 | Gemma2QModel | yes | To choose | Not run |
| Qwen3.5 | Qwen3_5QModel | yes | Qwen/Qwen3.5-0.8B | Both reduced-calibration CPU exports exceeded the 7-minute time limit |
| Phi | PhiQModel | yes | microsoft/phi-2 | Both 7.15.0 CPU exports reached layer 0 and exceeded the 4-minute time limit |
| Falcon | FalconQModel | yes | tiiuae/falcon-rw-1b | Both reduced-calibration CPU exports reached layer 2 and exceeded the 7-minute time limit |
| BERT | BertDecoderQModel | no | To choose | Not run |
| XLM-RoBERTa | XLMRobertaDecoderQModel | no | To choose | Not run |
| RoBERTa | RobertaDecoderQModel | yes | To choose | Not run |
| CamemBERT | CamembertDecoderQModel | no | To choose | Not run |

Notes:

- Test model names not yet run are unverified: check that they exist, their size
  and access requirements, and that the layer sizes work with group size 128.
- GPTQModel's BERT, XLM-RoBERTa, RoBERTa and CamemBERT classes are decoder
  variants, while CT2 converts these families as encoders. They may not apply.
- CT2 families that GPTQModel does not register are out of scope: M2M100,
  Wav2Vec2, Wav2Vec2-BERT, T5, mT5, UMT5, MixFormerSequential, RW, DistilBERT,
  T5Gemma and T5Gemma 2.

## Conversion pipeline

Every test model in A and B is quantized to AWQ with GPTQModel and then converted to
CT2, once as `gemm` and once as `gemv`. Run from the repository root:

```bash
E=build/gptq-e2e
P=$E/venv/bin/python
S=gptqmodel_test
export LD_LIBRARY_PATH=$PWD/build/dolly:$PWD/build/dolly/local/lib

name=qwen3                 # family
repo=Qwen/Qwen3-0.6B       # test model from the table

$P -c 'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])' \
    $repo $E/$name/source
for fmt in gemm gemv; do
    # 1. Hugging Face -> AWQ
    $P $S/quantize.py $E/$name/source $E/$name/awq-$fmt $fmt
    # 2. AWQ -> CT2 (do not pass --quantization)
    $P $S/convert.py --model $E/$name/awq-$fmt --output_dir $E/$name/ct2-$fmt \
        2>&1 | tee $E/$name/convert-$fmt.log
done
```

A conversion that exits with status 0 is not enough: check the log for
`MISSING` and `UNEXPECTED` weights.

On this machine's CPU, Qwen2.5-0.5B took roughly 10 minutes to quantize per
format. Larger models will take longer. Gated models need Hugging Face access.

## Steps per family

Scripts are in `gptqmodel_test/`. Checkpoints and environments go in `build/gptq-e2e/`. `rename.py` only knows the
Qwen2 names, so check the saved names for each new family.

1. Quantize with `quantize.py` (4-bit, group size 128, zero points), `gemm` and `gemv`.
2. Compare tensor names in the source and quantized checkpoints.
3. Convert the checkpoint as saved. Check the load report for missing and unexpected weights.
4. If names differ, restore them with `rename.py` and convert again.
5. CPU, `gemm` only: run `compare.py`.
6. CUDA, `gemm` and `gemv`: run `run_gpu.sh`.

## Translation evaluation

Run English-to-Catalan translation for the six AWQ-supported families in
section A, using one checkpoint per family. Compare CT2 INT8 (`int8_float16`)
and CT2 AWQ (GEMM with FP16 activations) on CUDA using sacreBLEU and generated
tokens per second. Use the same first 200 FLORES-200 devtest sentences, prompt,
tokenizer and greedy decoding settings for both formats of each model. Use the
model's chat template when available and a plain translation prompt otherwise.
Run CT2 INT8 even if the corresponding AWQ checkpoint is unavailable. The data
is in `gptqmodel_test/flores200/`. Retain the unquantized Transformers and
GPTQModel AWQ runs for Qwen3-0.6B as references.

Run a third CT2 comparison with the CUDA library built from `origin/master`
at `31c2ab60`, before the branch's eight-slice FP16 reduction change
(`ceab3091`). Use the same converted AWQ GEMM checkpoint, CUDA architecture,
build options and translation settings for both AWQ runs.

`translate.py` runs one engine per process. Run `results.py` after each
evaluation. It writes `gptqmodel_test_plan_results.html` with separate CUDA and ROCm
tables, read from `results_cuda/` and `results_rocm/`. The **Old reference** section
uses `results_cuda_old/` and `results_rocm_old/`. The CUDA table uses one
row per model with BLEU and tokens per second for CT2 INT8, CT2 AWQ and master AWQ.
The CT2 AWQ columns also show the percentage change relative to CT2 INT8 for
each metric when both scores are available and the INT8 baseline is positive.

With the source checkpoints and any converted AWQ GEMM checkpoints prepared in
the work directory, run all six CT2 comparisons with
`python gptqmodel_test/benchmark_cuda.py build/gptq-e2e`.
To measure the master AWQ baseline, run the same command and add
`--master-lib-dir /path/to/master/install/lib`.

The ROCm run compares the same two formats on an AMD GPU with a `-DWITH_HIP=ON`
build. AWQ checkpoints need FP16 tensors (`rename.py INPUT OUTPUT float16`):
`python gptqmodel_test/benchmark_cuda.py build/gptq-rocm --device rocm`.

## Running on a CUDA machine

Build CTranslate2 with `WITH_CUDA=ON`, install the Python package, then run
from the repository root. The standard CUDA environment uses GPTQModel 7.15.0
and Transformers 5.27.1, pinned in `requirements-cuda.txt`.

```bash
python -m pip install -r gptqmodel_test/requirements-cuda.txt
gptqmodel_test/run_gpu.sh /path/to/work                                     # Qwen3-0.6B, with translation
gptqmodel_test/run_gpu.sh /path/to/work Qwen/Qwen2.5-0.5B-Instruct
gptqmodel_test/run_gpu.sh /path/to/work TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

It checks `gemm` and `gemv` and runs the CT2 translation evaluation for the
selected model. CUDA translation JSON files go to one directory per model
under `gptqmodel_test/results_cuda/`. The HTML report uses the fixed filename above.

### Tesla T4 compatibility run

The initial CUDA results in section A use CTranslate2 4.9.5, GPTQModel 7.10.0,
PyTorch 2.14.1+cu126 and Transformers 5.27.1. The installed NVIDIA 550.90.07
driver could run the CUDA 12 build. The CUDA 13.2 compatibility library returned
`CUDA_ERROR_SYSTEM_DRIVER_MISMATCH` with the test plan's pinned PyTorch release.

Quantization used FP16, group size 128 and the documentation calibration text.
GPTQModel's native AWQ extension failed to compile on the T4 because it builds a
BF16 kernel that requires compute capability 8.0. The run used GPTQModel's Torch
AWQ backend for GEMM packing and logit comparisons. GEMV conversion used explicit
selection of the Triton class to load packed tensors on CPU, and its logit
comparisons used the Triton backend on CUDA. The numbers in the CUDA column are
KL divergence in nats per token against GPTQModel on the same checkpoint.
The GPTQModel translation reference used the Triton GEMM backend.
The Gemma 3 test checkpoint uses the text-only `gemma3_text` configuration.

The Gemma 4 E2B INT8 conversion stopped when CTranslate2 rejected the model's
20 KV-shared layers. Phi-3 and Gemma 3 completed INT8 translation in the initial
run, where AWQ stopped during GPTQModel quantization.

An isolated check of the GPTQModel 7.15.0 rotary replay code matched Transformers
5.27.1 for full and sliding attention on both Gemma checkpoints. End-to-end AWQ
quantization with 7.15.0 is still pending on a compatible CUDA stack.

All three GEMM checkpoints produced by GPTQModel 7.10.0 converted as saved,
with their original tensor names. The three GEMV checkpoints kept their
original tensor names and converted with the explicit loader. The CUDA GEMV
tests failed for Qwen2 and TinyLlama.
Their packed scale tensors have padding. For example, Qwen2's attention input
width is 896 and its packed scale rows have 8 entries for 7 groups. The current
CUDA GEMV code divides the input width by the padded row width, giving 112
for this checkpoint with group size 128.

### Gemma rerun with GPTQModel 7.15.0

The rerun used GPTQModel 7.15.0 and Transformers 5.27.1 with PyTorch 2.15.0+cpu.
Checkpoint preparation used CUDA 12 BLAS through CuPy for linear accumulation
and clipping dot products. Calibration used the same documentation text and
AWQ GEMM settings. CTranslate2 ran inference on the same Tesla T4.

Gemma 3 saved an AWQ GEMM checkpoint. Conversion as saved reported missing
weights. Conversion after restoring Transformers tensor names reported only
the expected missing `qzeros_format` markers. The translated models are in
the CUDA results table. The Gemma 4 E2B INT8 rerun reproduced the KV-sharing
conversion error. The 7.15.0 GEMM diagnostic completed the first decoder layer
and entered the second. Quantization stopped there because the CT2 loader
rejects this checkpoint's shared layers for both INT8 and AWQ.

### Gemma 4 12B dense CUDA run

The dense Unified checkpoint is `google/gemma-4-12B-it` at revision
`43c9d014b231474fa7212dbb48a762566c2b255d`. On the Tesla T4, CT2
`int8_float16` scored 35.26 BLEU at 12.1 tokens/s on the 200-sentence
English-to-Catalan benchmark. The `e349df39` rerun reproduced 35.26 BLEU at
11.9 tokens/s after reconverting the pinned source checkpoint.

The partial RoPE converter now reorders Q/K before fusion, keeping the
packed weights, scales, zero points, and normalization weights aligned.
Synthetic GEMM and GEMV conversion tests verified the exact channel order,
including the unpermuted value projection when keys and values share weights.
The pinned GPTQModel checkpoint requires quantization before the branch and
master AWQ translation runs.

## Pass criteria (proposed)

- The checkpoint converts as saved, with no missing weights other than `qzeros_format`.
- CPU: KL against GPTQModel with emulated INT8 activations is at most 0.05 nats/token
  (measured: Qwen2.5 0.012 and Qwen3 0.011 on 79 tokens, TinyLlama 0.009 on 98).
- CUDA: KL against GPTQModel on the same checkpoint is at most 0.05 nats/token.

## Known problems

- `gptqmodel` must be imported before conversion (`convert.py` does this).
- Saved module names differ from Transformers, and the converter does not stop on missing weights.
- The experimental CPU path needs FP32 AWQ tensors, so BF16 checkpoints must be cast.
- Not yet checked: whether older GPTQModel releases, such as 7.6.0, save the original names.
