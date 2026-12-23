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
