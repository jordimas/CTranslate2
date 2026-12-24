# AWQ test results · December 23, 2026

Tested converter source at `43b6506e` on the `awq` branch with the local
quality runner, a cached CT2 4.9.4 runtime, PyTorch 2.10.0+cpu, and Transformers
5.23.0. The small CT2 scoring fixture also ran on the cached CT2 4.9.1 runtime.
The initial Qwen2.5-0.5B GEMM run stopped at the sandbox's CUDA preflight before
downloading or quantizing the checkpoint. A host-level check subsequently
confirmed a Tesla T4 with driver 550.90.07. The Qwen2.5 CUDA pilot completed.
CT2 conversion parity passed, and the AWQ export exceeded the quantization
quality budget.

| Check | Result | Evidence |
| --- | --- | --- |
| Release-gate utility tests | Pass | 12 tests passed. |
| CT2 prefill and cached-decode scoring | Pass on CPU | A small float32 decoder's cached decode target-token scores matched full-sequence scoring. |
| Qwen2 grouped-query AWQ packing | Pass at the loader boundary | Synthetic GEMM/128, GEMV/64, and GEMV/128 fixtures preserved all Q/K/V weight codes, zero points, and scales against independent unpacking. All three CT2 specs serialized. |
| Qwen2 Q/K/V bias preservation | Fail | The same three fixtures supplied nonzero projection biases. The fused AWQ linear spec lost them. |
| Qwen2 invalid group size | Fail | A synthetic AWQ checkpoint with `group_size=0` passed CT2 spec validation and produced a serialized model. |
| Unsupported formats and missing zero points | Pass at the loader boundary | The Qwen2 loader rejected `compressed-tensors` and GEMV_FAST metadata and stopped on missing `qzeros`. Public CLI runs exited before creating an artifact, but missing checkpoint weights or GPTQModel prevented exercising the intended CLI errors. |
| Existing Gemma 4 dense conversion tests | Pass on CPU | Both tests passed, including heterogeneous attention and sliding-window generation. |
| Gemma 4 top-level AWQ metadata | Fail | A synthetic multimodal-style config with AWQ metadata at the top level caused the loader to request dense `weight` from a packed projection. |
| Gemma 4 packed rotary permutation | Fail | With metadata supplied to the text config, GEMM/128 raised a shape error. For GEMV/128, Q/K weight rows matched the unpacked reference, but the scales and zero points remained in the original channel order. |
| Synthetic Qwen2 GEMM prefill on Tesla T4 | Pass | After the bias fix, GEMM/128 matched independent FP32 dequantized reference logits. Maximum absolute logit error was 0.001312 for two tokens and 0.027817 for eight tokens, covering both GEMM dispatch paths. |
| Synthetic Qwen2 GEMV prefill on Tesla T4 | Fail | GEMV/64 and GEMV/128 produced NaNs with synthetic 256-wide and 1024-wide models. The fixture supplies packed tensors directly and needs a real exporter checkpoint to isolate the failure. |
| Full-checkpoint Qwen2.5 GEMM/128 on Tesla T4 | Conversion parity passed. Quantization quality failed. | The public CLI produced a CT2 artifact with byte-identical model weights to the quality runner. See the scores below. |

The Qwen2 packing fixtures used a one-layer, 256-wide decoder with two query
heads and one KV head. Each projection had deterministic INT4 codes, distinct
zero points and scales, and a nonzero bias where the architecture declares one.
The Gemma 4 fixture used both sliding and full attention, with local and global
head sizes of 64 and 128. Its independent reference applied the rotary output
channel permutation to Q and K codes, scales, and zero points.

## Follow-up order

1. The follow-up change preserves Q/K/V biases in
   [prequantized linear fusion](../../python/ctranslate2/converters/utils.py).
   The GEMM and GEMV regression tests pass. Invalid group-size validation
   remains open.
2. Fix [Gemma 4 AWQ config lookup and rotary handling](../../python/ctranslate2/converters/transformers.py#L2784)
   before qualifying Gemma 4.
3. Repeat the Qwen2.5 pilot with a larger representative calibration sample.
   Keep the held-out data and thresholds fixed. Continue through the
   [checkpoint matrix](awq-test-plan.md) before claiming support beyond the
   tested conversion case.

## Full-checkpoint pilot environment

The T4 pilot uses `Qwen/Qwen2.5-0.5B-Instruct` at
`7ae557604adf67be50417f59c2c2f167def9a775`, GPTQModel 7.6.0, Transformers
5.23.0, PyTorch 2.11.0+cu126, and Tokenicer 0.0.14. GEMM/128 uses the
GPTQModel Torch backend for packing and reference scoring, plus CT2's CUDA
kernels for inference. Calibration uses 128 SQuAD training rows and held-out
scoring uses the first 32 distinct validation contexts in the cached corpus.

| Input | SHA-256 |
| --- | --- |
| Calibration text | `3de5de32a679ecf7ab82a28186a07d28ed89a90fd0026bc78d1f2b65650e963b` |
| Held-out text | `da4cead0f40f24ecb3a8885f2b68608c805fa1058c52a44709f891e59949efae` |

The initial import exposed a Transformers compatibility issue: Transformers
5.23 represents the AWQ layout as `format`. The importer now accepts both that
field and legacy `version`. The retry reused the saved GPTQModel export and
scored 4,349 held-out prefill tokens and 256 generated decode tokens.

| Metric | Observed (nats/token) | Limit | Result |
| --- | ---: | ---: | --- |
| Quantization NLL increase | 0.27557 | 0.10 | Fail |
| CT2 prefill token NLL MAE | 0.01405 | 0.05 | Pass |
| CT2 cached-decode token NLL MAE | 0.01093 | 0.05 | Pass |

Mean next-token NLL was 2.42139 for the dense source, 2.69696 for the packed AWQ
reference, and 2.69729 for CT2. Performance and other hardware remain unqualified.

## Larger calibration retest

The retest kept the pinned Qwen2.5 revision, GEMM/128 layout, T4, held-out
contexts, and quality limits. It selected the first 384 unique normalized
contexts in the cached SQuAD training Parquet, preserving the first question
for each context. The resulting calibration text had SHA-256
`e3d7a0e0ab82835fe5e1183b1aa5caa7564d8dbabb6fab8b1550ca6325cac2cd`.

| Metric | 128 samples | 384 samples | Limit | Retest |
| --- | ---: | ---: | ---: | --- |
| Quantization NLL increase | 0.27557 | 0.28696 | 0.10 | Fail |
| CT2 prefill token NLL MAE | 0.01405 | 0.01393 | 0.05 | Pass |
| CT2 cached-decode token NLL MAE | 0.01093 | 0.01203 | 0.05 | Pass |

The retest scored 4,349 prefill tokens and 256 decode tokens. The mean NLL was
2.42139 for the dense source, 2.70835 for the packed AWQ reference, and 2.70899
for CT2. This model and workload still fail the preset quantization quality
gate. A repeat using the same export on the fresh branch build reproduced the
prefill result and passed the cached-decode budget with MAE 0.01230.

The same export passed a mixed-length batch with 32- and 1,024-token inputs
on the fresh build. Batch versus single-request prefill MAE was 0.01780.
Against GPTQModel, prefill MAE was 0.01357 and cached-decode MAE was 0.01375.

## Expanded T4 coverage

These cases use the same GPU and Python dependency versions as the Qwen2.5
pilot. The fresh-export smoke cases use smaller calibration and evaluation
sets. Their results apply to the named checkpoints and workloads.

| Checkpoint and revision | Layout | Observed result |
| --- | --- | --- |
| `unsloth/gemma-3-270m` at `edcf1fe` | GEMM/128 target | Failed before export. The dense FP16 CUDA source produced non-finite logits. The same prompt produced finite logits in FP32 on CPU. |
| `Qwen/Qwen3-0.6B` at `c1899de` | GEMM/128 | Passed CT2 parity with prefill MAE 0.01276 and cached-decode MAE 0.01132. Failed the 0.10 export budget with a 0.16744 NLL increase. This smoke run used 64 calibration samples and scored 798 prefill and 64 decode tokens. |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` at `fe8a4ea` | GEMM/128 | The fresh export met the three smoke budgets over 900 prefill and 64 decode tokens after 64 calibration samples. Quantization NLL increased by 0.03157, and CT2 prefill and decode MAE were 0.00737 and 0.00922. The outer shell later returned 127 because its script was edited while running. The quality runner had already emitted its passing JSON. |
| `microsoft/Phi-3-mini-4k-instruct` at `f39ac1d` | GEMM/128 target | GPTQModel 7.6.0 stopped during packing with `KeyError: 'q_zeros'`. CT2 import of a fresh export was blocked. The legacy checkpoint below passed the CT2 runtime smoke test. |
| `mistralai/Mistral-7B-Instruct-v0.3` at `c170c70` | GEMM/128 target | The GPU-resident export ran out of VRAM during GPTQModel's clipping search. A CPU-staged retry passed that point and reached layer 9 of 32 before the 180-second smoke-test limit. The legacy checkpoint below passed the CT2 runtime smoke test. |
| `TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ` at `2e78382` | Legacy GEMM/128 | Passed conversion, single and mixed-length batch prefill, and eight cached decode steps. Packed-reference comparison passed with prefill MAE 0.00540 and decode MAE 0.00147. |
| `TheBloke/Mistral-7B-Instruct-v0.2-AWQ` at `f970a2b` | Legacy GEMM/128 | Passed conversion, single and mixed-length batch prefill, and eight cached decode steps on the fresh branch build. |
| `elysiantech/phi-3-mini-4k-instruct-awq-4bit` at `ff88ee2` | Legacy GEMM/128 | Passed conversion, single and mixed-length batch prefill, and eight cached decode steps on the fresh branch build. |
| `ybelkada/vicuna-7b-awq-test-2` at `30c99c6` | Legacy GEMV | Transformers/GPTQModel failed to select a compatible quantized linear layer before the CT2 loader ran. |

The loader fixtures still reproduce invalid group-size acceptance. Gemma 4
packed import remains blocked by the metadata and rotary-permutation defects
reported above. A different GPU and a qualified performance baseline are
needed for the broader hardware and performance cases in the plan.

The public CLI checks used copies of the Qwen2.5 AWQ export with edited
`config.json` metadata. Unknown quantization method and zero group size each
exited with status 1 and produced no CT2 artifact. The unknown method surfaced
as an attribute error. A conflicting `gemv_fast` declaration in
`config.json` alongside the original GEMM sidecar metadata produced an
artifact with exit status 0. This case tests conflicting metadata, with GEMM
tensors in the source fixture.

The cached wheel rejected INT32 dequantization during legacy Mistral and Phi-3
generator initialization. The same artifacts loaded and ran on the freshly
built branch runtime, so the table records the fresh-build results.

Fresh-build synthetic GEMM/128 prefill passed at both dispatch sizes. Maximum
absolute logit error was 0.00128 for two tokens and 0.00172 for eight tokens.
Fresh-build GEMV/64 and GEMV/128 reproduced non-finite logits at widths of 256
and 1024, so GEMV remains unqualified.

## Branch regression suites

Built the native library and test binary from branch commit `7839a72b` with
CUDA 11.8, SM 75, and the Ruy CPU backend.

| Suite | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| Native suite with GPU hidden | 411 | 288 | 0 |
| Native suite with Tesla T4 visible | 683 | 16 | 0 |
| Release-gate Python utilities | 12 | 0 | 0 |
| AWQ, Gemma, Qwen3.5, and model-spec Python tests with fresh CUDA bindings | 225 | 40 | 1 |

The Python failure is the Gemma 2 `mqa-cuda-int8_float16` cached greedy
decode test. The same test fails against PR base `76956a1d` with the same
actual token 50 and expected token 16. The native source and headers match
that base.

## Targeted rerun for the seven AWQ loader families

The rerun used the fresh CUDA build from `7839a72b` with the same T4 and
software environment as the larger retest. The changes through `0366e3cb`
affect the guide and test report. Each packed-checkpoint case used a fresh
conversion and scored two held-out contexts and eight generated tokens per
context against a reference loaded from the same packed checkpoint. The parity limit
was 0.05 nats/token for both prefill and decode. A packed-reference pass
qualifies this conversion smoke test. The dense-to-AWQ quality results are
listed separately above.

The AWQ and dense Gemma 4 regression set passed all 10 tests. GEMV/64 and
GEMV/128 again produced non-finite logits in the independent synthetic
fixture on the fresh CUDA build.

| CT2 AWQ loader | Checkpoint and revision | Layout | Prefill MAE | Decode MAE | Result |
| --- | --- | --- | ---: | ---: | --- |
| Llama | `TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ` at `2e78382` | GEMM/128 | 0.00540 | 0.00147 | Passed parity. |
| Mistral | `TheBloke/Mistral-7B-Instruct-v0.2-AWQ` at `f970a2b` | GEMM/128 | 0.00636 | 0.00695 | Passed parity. |
| Phi-3 | `elysiantech/phi-3-mini-4k-instruct-awq-4bit` at `ff88ee2` | GEMM/128 | 0.01635 | 0.01223 | Passed parity against the Transformers AWQ reference. |
| Qwen2 | `Qwen/Qwen2.5-0.5B-Instruct` at `7ae5576`, saved 384-sample export | GEMM/128 | 0.00944 | 0.00774 | Passed parity. |
| Qwen3 | `Qwen/Qwen3-0.6B` at `c1899de`, fresh 16-sample export | GEMM/128 | 0.01276 | 0.01132 | Passed parity. The dense-to-AWQ NLL increase was 0.16744, above the 0.10 limit. This run used eight held-out prompts. |
| Gemma 3 | `gaunernst/gemma-3-1b-it-int4-awq` at `61b0a54` | GEMM/128 | 0.03124 | 0.02660 | Passed parity. This is an existing packed checkpoint. The fresh 270M export case above still has a dense FP16 blocker. |
| Gemma 4 | `mattbucci/gemma-4-12B-AWQ` at `c4a82ee` | GEMM/128 | — | — | Failed CT2 conversion. The loader requested dense `weight` on a packed projection after reading the text config without its top-level AWQ metadata. |

For the Phi-3 reference, GPTQModel's wrapper reported unused packed
`gate_up_proj` tensors. The Transformers loader with the AWQ Torch backend
loaded the same checkpoint with zero missing or unexpected keys and produced
the reported parity result. The other passing rows used GPTQModel for the
packed reference.

## Qwen2.5 GEMM/128 AWQ versus native INT8 on CUDA

Both CT2 artifacts use `Qwen/Qwen2.5-0.5B-Instruct` at
`7ae557604adf67be50417f59c2c2f167def9a775` and the identical vocabulary.
The AWQ artifact uses the 384-sample GPTQModel export. The INT8 artifact
was converted directly from the dense checkpoint with `int8_float16` and
loaded with that compute type. Both ran on the fresh CT2 4.9.4 branch build
on the Tesla T4, driver 550.90.07.

The latency benchmark used batch size one and 32 greedy output tokens, with
EOS stopping disabled to hold the output length fixed. Each prompt length
used three prefixes, two warm-up calls per format, and 12 timed calls per
format in alternating order. The timer started on the pretokenized request
with both models already loaded and no static prompt cache. Time to first
token ends at the first CT2 callback. Decode time per token is the interval
between the first and last callbacks divided by 31. Request latency ends
when generation returns. The table reports medians except for request p90.

| Input tokens | AWQ first token (ms) | INT8 first token (ms) | AWQ decode (ms/token) | INT8 decode (ms/token) | AWQ request (ms) | INT8 request (ms) | AWQ request p90 (ms) | INT8 request p90 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 221.13 | 14.62 | 6.11 | 5.74 | 410.58 | 192.53 | 413.37 | 194.33 |
| 512 | 912.37 | 48.36 | 6.59 | 6.24 | 1,116.97 | 242.11 | 1,118.94 | 245.80 |
| 1,024 | 1,882.52 | 138.75 | 7.47 | 7.04 | 2,114.61 | 357.40 | 2,123.84 | 359.60 |

Latency reductions use AWQ as the baseline (`100 × (1 − INT8 / AWQ)`).

| Input tokens | First token | Decode per token | Full request | Request p90 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 93.4% | 6.1% | 53.1% | 53.0% |
| 512 | 94.7% | 5.3% | 78.3% | 78.0% |
| 1,024 | 92.6% | 5.7% | 83.1% | 83.1% |

The first-token interval accounts for most of the gap. With a 1,024-token
prompt it accounts for about 1.74 seconds of the 1.76-second difference in
median full-request latency. The CUDA linear layers take different paths.
For fewer than 1,024 input rows, [AWQ GEMM dispatch](../../src/layers/common.cc)
uses a kernel that unpacks 4-bit weights and applies group scales and zero
points during the multiply. It writes eight partial outputs along the
reduction dimension, which CT2 sums in a separate operation. At 1,024 input
rows and above it materializes FP16 weights before GEMM. Native INT8 uses
CT2's INT8 dispatch, whose CUDA fallback calls cuBLAS with INT8 inputs and
INT32 accumulation. These implementation differences can explain why a
smaller weight file yields slower prompt processing. The benchmark uses
wall-clock timings, so the cost of each kernel and the active dispatch at
the longest prompt still need confirmation with a CUDA trace.

| Format | Mean NLL | Perplexity | NLL increase over dense FP16 | CT2 model weights |
| --- | ---: | ---: | ---: | ---: |
| Dense FP16 reference | 2.42139 | 11.26 | — | — |
| AWQ GEMM/128 | 2.70899 | 15.01 | 0.28760 | 437.11 MiB |
| INT8/FP16 | 2.48746 | 12.03 | 0.06607 | 472.98 MiB |

Both CT2 artifacts scored the same 4,349 held-out target tokens used in the
earlier Qwen2.5 retest, with the same input hash and dense FP16 reference.
The CT2 AWQ score closely matches the reloaded packed reference above, so
most of the loss relative to dense FP16 was already present in the export.
INT8 perplexity was 19.9% lower than AWQ perplexity on this corpus. The AWQ
weights file was 7.6% smaller (35.86 MiB). These results cover one model,
one T4, and batch size one. Peak GPU memory, dense FP16 latency, and
downstream task accuracy remain unmeasured in this comparison.

## Expanded T4 comparison of AWQ versus native INT8

Three checkpoint pairs completed the benchmark. The fourth pair, Phi-3,
completed two prompt lengths before the run stopped. Both formats used the
CT2 4.9.4 CUDA build from `7839a72b` on a 15,360 MiB Tesla T4 with driver
550.90.07. The benchmark used the same batch-one, uncached, 32-output-token
methodology as above, with 12 timed calls per format per prompt length.
Within each completed pair, both CT2 artifacts had identical vocabularies
and used the same prompt and scoring token IDs.

The native INT8 artifacts were converted directly from the pinned dense
checkpoints with `int8_float16`. Each local GPTQModel export shares the
exact source revision of its INT8 baseline. The published TinyLlama and
Phi-3 AWQ checkpoints identify their dense base models. The exact source
revisions used by those publishers could not be verified.

| Checkpoint | Dense baseline revision | AWQ GEMM/128 checkpoint or export |
| --- | --- | --- |
| TinyLlama 1.1B Chat v1.0 | [`fe8a4ea`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6) | [`TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ` at `2e78382`](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ/tree/2e78382c2b2faaea451c75e11f8df72ddd2d1e39) |
| Qwen2.5 0.5B Instruct | [`7ae5576`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | GPTQModel, 384 samples |
| Qwen3 0.6B | [`c1899de`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | GPTQModel, 16 samples |
| Phi-3 Mini 4K Instruct (partial) | [`f39ac1d`](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/tree/f39ac1d28e925b323eae81227eaba4464caced4e) | [`elysiantech/phi-3-mini-4k-instruct-awq-4bit` at `ff88ee2`](https://huggingface.co/elysiantech/phi-3-mini-4k-instruct-awq-4bit/tree/ff88ee2fefcc34fe53d318ae92b5d4ebc8347433) |

Each paired cell lists AWQ first and INT8 second. Request reduction is relative
to AWQ. p90 and median use the same 12 calls per format.

| Checkpoint | Input tokens | First token (ms) | Decode (ms/token) | Request median (ms) | Request p90 (ms) | INT8 request reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLlama 1.1B Chat v1.0 | 128 | 313.91 / 25.42 | 7.93 / 9.06 | 561.02 / 306.51 | 562.33 / 308.57 | +45.4% |
| TinyLlama 1.1B Chat v1.0 | 512 | 1,285.58 / 105.57 | 9.11 / 10.20 | 1,568.63 / 421.74 | 1,571.90 / 424.38 | +73.1% |
| TinyLlama 1.1B Chat v1.0 | 1,024 | 2,691.01 / 282.90 | 10.81 / 11.80 | 3,026.33 / 648.34 | 3,031.78 / 651.59 | +78.6% |
| Qwen2.5 0.5B Instruct | 128 | 220.65 / 14.61 | 6.09 / 5.80 | 409.93 / 194.53 | 414.21 / 195.77 | +52.5% |
| Qwen2.5 0.5B Instruct | 512 | 912.24 / 47.56 | 6.57 / 6.25 | 1,115.89 / 241.68 | 1,118.92 / 244.93 | +78.3% |
| Qwen2.5 0.5B Instruct | 1,024 | 1,870.60 / 135.57 | 7.40 / 7.01 | 2,100.52 / 353.11 | 2,108.62 / 355.15 | +83.2% |
| Qwen3 0.6B | 128 | 255.38 / 19.11 | 7.33 / 7.24 | 482.82 / 243.90 | 484.35 / 254.81 | +49.5% |
| Qwen3 0.6B | 512 | 1,076.10 / 88.14 | 8.74 / 8.55 | 1,347.69 / 353.37 | 1,354.39 / 355.96 | +73.8% |
| Qwen3 0.6B | 1,024 | 2,276.32 / 262.03 | 10.97 / 10.57 | 2,616.73 / 589.88 | 2,625.68 / 593.78 | +77.5% |
| Phi-3 Mini 4K Instruct (partial) | 128 | 837.78 / 78.44 | 21.90 / 26.16 | 1,517.59 / 890.53 | 1,521.28 / 895.24 | +41.3% |
| Phi-3 Mini 4K Instruct (partial) | 512 | 3,428.20 / 272.34 | 24.97 / 28.98 | 4,203.04 / 1,170.65 | 4,220.01 / 1,176.01 | +72.1% |

| Checkpoint | Scored tokens | AWQ perplexity | INT8 perplexity | AWQ weights (MiB) | INT8 weights (MiB) | AWQ weights smaller |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLlama 1.1B Chat v1.0 | 4,976 | 6.55 | 6.35 | 730.25 | 1,050.94 | +30.5% |
| Qwen2.5 0.5B Instruct | 4,349 | 15.01 | 12.03 | 437.11 | 472.98 | +7.6% |
| Qwen3 0.6B | 4,349 | 25.07 | 21.30 | 515.12 | 570.42 | +9.7% |

Perplexity uses the held-out text and hash above. Token counts differ by
tokenizer, so compare the two formats within each checkpoint. Weights are
the serialized `model.bin` sizes. Peak VRAM and downstream task accuracy
were outside this benchmark.

The interrupted Phi-3 case produced the two timing summaries shown above.
It stopped during the 1,024-token case before the scoring pass and before
the raw per-call timings were saved. The queued Gemma 3 1B IT and Mistral
7B Instruct v0.2 runs did not start. Gemma 4 12B remains blocked on packed
AWQ metadata handling. GEMV/64 and GEMV/128 remain blocked by non-finite
results in the independent CUDA fixtures.

Use native INT8 as the default for the measured T4 workload. At 512 input
tokens, it reduced the median 32-token request latency by 73.1–78.3% on
the three completed models and had lower held-out perplexity on all three.
AWQ reduced decode time per token from 10.20 to 9.11 ms for TinyLlama and
from 28.98 to 24.97 ms in the partial Phi-3 run at that prompt length.
The first-token delay dominated both requests. The smaller AWQ files
support keeping it as an import option and evaluating it for workloads
where GPU capacity is the deciding constraint. This run did not establish
whether AWQ lets a larger model fit on the T4.

## TinyLlama AWQ runtime comparison on T4

All three runtimes used [TinyLlama 1.1B Chat v1.0 AWQ at `2e78382`](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ/tree/2e78382c2b2faaea451c75e11f8df72ddd2d1e39),
a 4-bit GEMM checkpoint with group size 128 and zero points, on a Tesla T4
with driver 550.90.07. CTranslate2 4.9.4 was built from `889a6ff7` with
CUDA 11.8 and imported the packed weights with FP16 loading. LMDeploy used
the TurboMind backend. vLLM 0.20.2 ran in a Debian Bookworm container with
CUDA 12.9, Marlin linear kernels, Triton attention, and CUDA graphs for decode.

Each runtime received identical 38-token input IDs for the heat-pump chat
prompt and used batch size one, greedy decoding, and disabled prefix caching.
Each process warmed up once, then generated exactly 128 new tokens in each of
five timed calls. First-token latency is the median of five separate calls
that each generated one new token. Timing includes prompt processing and
excludes model initialization and tokenization. Throughput divides 128 by
the median generation time. Each successful process completed within 60 seconds.

| Runtime | First token (ms) | 128-token generation (s) | Output tokens/s |
| --- | ---: | ---: | ---: |
| LMDeploy 0.18.0 TurboMind AWQ | 9.73 | 0.512 | 249.9 |
| vLLM 0.20.2 AWQ Marlin | 26.67 | 0.676 | 189.3 |
| CTranslate2 4.9.4 AWQ GEMM | 96.42 | 1.075 | 119.1 |

TurboMind delivered 2.10× CTranslate2's throughput and vLLM delivered 1.59×
for this workload. These are end-to-end request timings, including runtime
and scheduler overhead. The smoke check verified output length and nonempty
decoded text. Output quality and token-level parity across these runtimes
were outside this comparison.

The original Gemma 3 1B AWQ checkpoint produced no external-runtime timing
on this T4. TurboMind rejected the architecture, and vLLM rejected FP16 for
`gemma3_text` because of numerical instability.

### Per-call timings

Each list is in execution order, in milliseconds.

| Runtime | First-token calls (ms) | 128-token calls (ms) |
| --- | --- | --- |
| TurboMind | 6.962, 9.827, 9.347, 9.746, 9.727 | 513.047, 509.991, 512.651, 511.027, 512.265 |
| vLLM | 26.971, 25.632, 26.669, 26.909, 24.107 | 675.516, 676.169, 677.060, 672.217, 676.779 |
| CTranslate2 | 97.482, 96.506, 95.617, 96.418, 96.379 | 1,073.125, 1,074.942, 1,074.998, 1,077.800, 1,077.142 |

#### Prompt before applying the chat template

> Explain how a heat pump heats a home in winter. Give a concrete example and use plain language.

#### Input token IDs

```text
529 29989 1792 29989 29958 13 9544 7420 920 263 12871 282 3427 540 1446
263 3271 297 13851 29889 25538 263 18387 1342 322 671 8656 4086 29889 2
13 29966 29989 465 22137 29989 29958 13
```
