# Sliding-window decoder validation

CPU FP32 and Radeon 8060S (ROCm) FP32, FP16 and BF16 passed with standard attention.

- [ ] NVIDIA CUDA. Run standard attention in FP32, FP16 and supported BF16 modes.
- [ ] NVIDIA FlashAttention 2. Build with `WITH_FLASH_ATTN=ON` on Ampere or newer and repeat with `flash_attention=True` in FP16 and supported BF16.
- [ ] Apple Silicon. Build with `WITH_MPS=ON` and run on `device="mps"` in FP32 and supported FP16/BF16 modes.

Build with `BUILD_TESTS=ON` and run `build/tests/ctranslate2_test tests/data --gtest_filter='AttentionTest.SlidingWindowFullSequence'` on each host. Also run the following model check on each target device, including FlashAttention separately.

1. Use small Mistral and Gemma 3 text models with a four-token window. Use one local and one global layer for Gemma 3. Convert the same FP32 weights used for the Hugging Face reference.
2. For token IDs `[2, 7, 11, 24, 41, 12, 16, 33, 55, 19, 44, 13, 48]`, test lengths 4, 5 and 13 individually, then batch the 13-token and 3-token prefixes together.
3. Compare every valid `forward_batch` logit against the Hugging Face CPU FP32 eager model. Expect one vector per input position. For `score_batch(..., max_input_length=0)`, compare each of the `length - 1` scores to the reference log probability for the next token.
4. Record the device, runtime, effective precision, attention mode and maximum absolute errors. For the small fixtures (seed 42, vocabulary 64, hidden size 32, intermediate size 64, two layers, four query heads, two KV heads, head dimension 8 and Gemma 3 query scale parameter 8), require finite outputs and errors below `3e-5` in FP32, `1e-2` in FP16 and `1e-1` in BF16.
