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
