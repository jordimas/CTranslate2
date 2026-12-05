# Sliding-window forward and scoring checks

CPU FP32 and AMD ROCm (Radeon 8060S, FP32/FP16/BF16) passed the Mistral
and Gemma 3 checks below with standard attention.

## Remaining hardware runs

- [ ] **NVIDIA CUDA, standard attention.** Build with `WITH_CUDA=ON`. Run the
  native and model checks with `device="cuda"` and `flash_attention=False`
  in FP32, FP16, and BF16 where supported.
- [ ] **NVIDIA FlashAttention 2.** On an Ampere or newer GPU, also build with
  `WITH_FLASH_ATTN=ON`. Repeat the model checks with `flash_attention=True`
  in FP16 and BF16 where supported. This exercises a separate attention kernel.
- [ ] **Apple Silicon, Metal Performance Shaders.** Build with `WITH_MPS=ON`.
  Run the native and model checks with `device="mps"` in FP32 and the supported
  FP16/BF16 modes. This also exercises copying windowed softmax rows through
  the MPS backend's CPU implementation.

## Native check

Configure the build with `BUILD_TESTS=ON` and run from the repository root.
Replace `build` with the build directory for the target platform.

```sh
build/tests/ctranslate2_test tests/data --gtest_filter='*SoftMax*'
```

Confirm that `SlidingWindowSoftMax` runs for the target device in the test
output. It checks zero-length rows, both edges of the window, and in-place
operation.

## Model checks

1. Use tiny Hugging Face Mistral and Gemma 3 text models with seed 42, vocabulary
   size 64, hidden size 32, intermediate size 64, two layers, four query heads,
   two KV heads, head dimension 8, 128 maximum positions, and a window of four.
   For Gemma 3, set the layer types to `["sliding_attention", "full_attention"]`
   and `query_pre_attn_scalar=8`. Convert the same weights to CTranslate2 in FP32.
2. Use the token IDs `[2, 7, 11, 24, 41, 12, 16, 33, 55, 19, 44, 13, 48]`.
   Test one sequence at each length of 4, 5, and 13. Then batch the full sequence
   with its first three tokens. Use the corresponding vocabulary strings for
   `score_batch`. Compute the reference for each unpadded sequence using the
   original Hugging Face model on CPU in FP32, in evaluation mode with eager attention.
3. Check that `forward_batch` returns shape `[batch_size, longest_length, 64]`.
   Compare every vocabulary logit at each valid position. For
   `score_batch(..., max_input_length=0)`, expect `length - 1` scores per
   sequence. Compare each score to the reference log-softmax at the previous
   position indexed by the actual next token.
4. Record the GPU, runtime version, effective compute type, attention mode, and
   maximum absolute error for logits and per-token scores. For these fixtures
   require finite values and errors below `3e-5` (FP32), `1e-2` (FP16), or
   `1e-1` (BF16). Record unsupported modes separately.
