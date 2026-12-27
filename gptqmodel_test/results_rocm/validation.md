# ROCm AWQ validation

Tested commit `e349df39` on an AMD Radeon 8060S (gfx1151) with the local HIP
build of CTranslate2 4.9.5, GPTQModel 7.15.0, Transformers 5.27.1, and PyTorch
2.16.0+cpu. The two AWQ layer tests and nine GPU floating-point layer tests passed.

## Checkpoint conversion and logit comparison

**All five original checkpoints failed the conversion criterion.** The converter
returned success despite reporting missing or unexpected weights. The table
counts grouped log entries, excluding `qzeros_format`. Restoring the Transformers
names before conversion eliminated these entries. For all four GEMM cases the
freshly converted `model.bin` matched the prepared ROCm benchmark file byte for byte.

| Model | Format | As saved | Restored | Prompt tokens | Top-1 agreement | KL (nats/token) |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | GEMM | 51 | 0 | 79 | 98.7% | 0.0012 |
| Qwen2.5 0.5B | GEMV | 51 | 0 | 79 | 97.5% | 0.0006 |
| Qwen3 0.6B | GEMM | 45 | 0 | 79 | 98.7% | 0.0008 |
| TinyLlama 1.1B | GEMM | 44 | 0 | 98 | 99.0% | 0.0006 |
| Gemma 3 1B | GEMM | 45 | 0 | 88 | 100.0% | 0.0005 |

All restored checkpoints passed the 0.05 nats/token threshold on the six prompts
from `compare.py`. CTranslate2 ran in FP16 on ROCm. The reference used GPTQModel
on CPU with the same packed weights, in FP32 for GEMM and FP16 for GEMV.
This comparison measures agreement with the quantized model.

## Coverage and limitations

- NVIDIA CUDA was unavailable. The archived CUDA scores and the family status
  tables in the test plan describe previous runs.
- Phi-3 quantization was stopped after the first layer took nearly five minutes.
  Only the prepared INT8 checkpoint was available for translation.
- Gemma 4 12B INT8 was converted from `google/gemma-4-12B-it` at
  `43c9d014b231474fa7212dbb48a762566c2b255d`. The synthetic partial-RoPE
  checks from `ae3d3b67` failed against this checkout. GEMM raised invalid
  reshape errors at head dimensions 16 and 64. GEMV at head dimension 16
  mismatched 40 of 96 values. No Gemma 4 AWQ translation was run.
- The first translation runs overlapped with checkpoint preparation and
  reference checks. Treat throughput as indicative, particularly for Qwen.
