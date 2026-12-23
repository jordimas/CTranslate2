# AWQ test results · December 23, 2026

Tested converter source at `43b6506e` on the `awq` branch with the local
quality runner, a cached CT2 4.9.4 runtime, PyTorch 2.10.0+cpu, and Transformers
5.23.0. The small CT2 scoring fixture also ran on the cached CT2 4.9.1 runtime.
The initial Qwen2.5-0.5B GEMM run stopped at the sandbox's CUDA preflight before
downloading or quantizing the checkpoint. A host-level check subsequently
confirmed a Tesla T4 with driver 550.90.07. Full checkpoint qualification is
pending.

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
| GPTQModel export, public AWQ import, and CUDA quality or performance | Blocked | The CUDA pilot stopped at preflight. The packed fixtures supplied tensors directly to the loader, so they did not exercise GPTQModel or Transformers checkpoint loading. |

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
3. Rerun the public Qwen2.5-0.5B GEMM/128 quality pilot on an NVIDIA CUDA
   runner. Continue through the [checkpoint matrix](awq-test-plan.md) after the
   first real export and inference run. No checkpoint has AWQ quality,
   performance, or hardware qualification from this run.
