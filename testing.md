# CUDA persistent softmax validation plan

Decide whether to enable the [one-warp implementation](src/ops/softmax_gpu.cu) in CTranslate2. Prioritize reproducible T4 results. Treat tests on other architectures as separate evidence. The revision-specific runs below are measured results. The remaining checklist describes proposed validation.

## V100 validation with the production wheel configuration

The [V100 report](testing_results_v100.md) compares CTranslate2 4.9.4 master at `0c906569` with the softmax branch at `927ad311`. Whisper encoder latency fell by 16.0–19.5%. WAV-to-text latency fell by 4.0–4.7% in three configurations and stayed within 0.4% of baseline for large-v3 FP16. The 1,500-column kernel saved about 48% at 24,000–30,000 rows and took 2.9× as long at 128 rows. Both builds passed 673 C++ tests with 11 identical skips and reported zero Compute Sanitizer errors or hazards.

### CUDA dispatch after the V100 benchmark

On CUDA, the persistent path requires SM 70 and at least 24,000 unmasked FP16 rows with 1,025–2,048 columns. The [V100 benchmark](testing_results_v100.md) measured the earlier implementation without that guard. At 24,000 rows, all three sampled eligible widths improved. The cutoff includes the batch-one Whisper medium and large-v3 encoder shapes from the benchmark.

A CUDA 11.8 V100 check passed all 26 focused tests. Nsight traced the existing kernel at 128 and 23,999 rows and the persistent kernel at 24,000 and 30,000 rows. Both batch-one Whisper encoders continued to use the persistent kernel.

## End-to-end CUDA rerun at `0ea2085a`

**Result.** Median WAV-to-text time fell by 8.00–8.75% across four configurations. The candidate completed all 20 pairs faster than the baseline. Normalized WER was unchanged on this sample. This rerun supersedes the interrupted runs on earlier revisions.

Compared `0c906569` (A) with `0ea2085a` (B) on one NVIDIA Tesla T4, SM 75, driver 550.90.07, CUDA 11.8, Release, OpenBLAS, no cuDNN. Both used two host threads, one Whisper model worker, batch 1, beam 5, English transcription without timestamps. INT8 means INT8_FLOAT16. The process verified its loaded library path. All 25 focused softmax tests passed on B.

Each run opened the [13 FLEURS en_us WAV files](https://github.com/jordimas/ct2-eval/blob/9533f64/competitors/whisper/data/en_us/ref.tsv) in manifest order (117.98 seconds), extracted features with WhisperProcessor, ran CTranslate2 generation on CUDA and decoded text. Model and processor loading, one warm-up on clip 1675 and WER scoring were outside the timer. Each measurement used a fresh process. Order by pair was AB, BA, AB, BA, AB. Savings use unrounded medians. Throughput is audio seconds per wall second.

| Model | Precision | A median s | B median s | Time saved | Throughput A → B | WER both | Changed clips |
|---|---|---:|---:|---:|---|---:|---:|
| medium | INT8 | 5.550 | 5.090 | 8.29% | 21.26× → 23.18× | 5.10% | 2 |
| medium | FP16 | 5.507 | 5.067 | 8.00% | 21.42× → 23.29× | 4.08% | 0 |
| large-v3 | INT8 | 9.275 | 8.464 | 8.75% | 12.72× → 13.94× | 4.76% | 0 |
| large-v3 | FP16 | 9.351 | 8.592 | 8.12% | 12.62× → 13.73× | 4.76% | 0 |

Only medium INT8 changed decoded text. Clip 1728 lost two commas and clip 1846 gained two. Outputs repeated across all five runs per build and configuration. WER used Transformers BasicTextNormalizer and JiWER. This small English sample cannot establish multilingual equivalence.

<details>
<summary>Elapsed seconds per run</summary>

| Model | Precision | Build | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pair 5 |
|---|---|---|---:|---:|---:|---:|---:|
| medium | INT8 | A | 5.4716 | 5.5569 | 5.5501 | 5.5267 | 5.5552 |
| medium | INT8 | B | 5.0901 | 5.0871 | 5.1095 | 5.0652 | 5.1166 |
| medium | FP16 | A | 5.5374 | 5.5069 | 5.4918 | 5.5091 | 5.4825 |
| medium | FP16 | B | 5.0653 | 5.0860 | 5.0665 | 5.0665 | 5.0754 |
| large-v3 | INT8 | A | 9.2277 | 9.2900 | 9.2752 | 9.2990 | 9.2676 |
| large-v3 | INT8 | B | 8.4640 | 8.4676 | 8.4428 | 8.4941 | 8.4456 |
| large-v3 | FP16 | A | 9.4009 | 9.2967 | 9.3639 | 9.3367 | 9.3514 |
| large-v3 | FP16 | B | 8.6071 | 8.5684 | 8.5911 | 8.6088 | 8.5919 |

</details>

The final rerun covered focused tests and end-to-end inference only. The broader validation was stopped when the revision changed. Full-suite, sanitizer and multilingual results on this revision are pending. See [separate ROCm measurements](testing_results_rocm.md) for the earlier HIP configuration.

## Earlier precomputed-feature experiment

The initial comparison covered CTranslate2 `11a2fef1`, CUDA 11.8, Tesla T4, INT8 weights, FP16 activations, beam 5 and 13 US English FLEURS clips. Each build ran in three fresh processes per model. Times are medians for inference over precomputed features.

| Model | Original | Persistent | Cached | Persistent time saved | Original → persistent WER | Changed token sequences |
|---|---:|---:|---:|---:|---:|---:|
| medium | 5.103 s | 4.654 s | 4.539 s | 8.8% | 5.10% → 5.10% | 2/13 |
| large-v3 | 8.890 s | 8.074 s | 7.966 s | 9.2% | 4.76% → 4.76% | 0/13 |

The standalone in-place kernel passed five random-input checks against FP64 at 1,025, 1,500, 1,536, 2,047 and 2,048 columns, with 1,027 rows each and maximum absolute error below 0.000245. This does not establish model quality or portability. The [upstream PyTorch kernel](https://github.com/pytorch/pytorch/blob/de268c7708b0143066180781e049a8a9186205ab/aten/src/ATen/native/cuda/PersistentSoftmax.cuh) is the design reference. The port has its own dispatch, indexing and integration.

## 1. Freeze the experiment

- [ ] Compare the base commit A with this branch B. Optionally add the separate cached prototype C from the original experiment if available. Never stack the patches. Record the exact SHA, submodule revisions and diff for each. Repeat on the intended merge base if it differs.
- [ ] From the dedicated branch checkout, create a detached baseline from the merge base. Run in a clean clone with the fork's master available. Initialize the pinned submodules in both trees. The original measurements predate this branch’s base, so rerun them on these builds.

```bash
set -eu
base=$(git merge-base HEAD origin/master)
git diff --check "$base" HEAD
git diff --stat "$base" HEAD
git worktree add --detach ../ct2-softmax-baseline "$base"
git -C ../ct2-softmax-baseline submodule update --init --recursive
git submodule update --init --recursive
```

- [ ] Match compiler, CUDA toolkit, flags and dependencies. For the previous T4 setup use OpenBLAS, no cuDNN and SM 75. Use an appropriate native architecture on other machines. Build identical test sources in both trees. From each tree run the following with a compatible CMake and initialized submodules.

```bash
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON \
  -DWITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DWITH_CUDNN=OFF \
  -DWITH_MKL=OFF -DWITH_OPENBLAS=ON -DOPENMP_RUNTIME=COMP \
  -DENABLE_CPU_DISPATCH=OFF -DBUILD_CLI=OFF
cmake --build build-verify --target ctranslate2_test --parallel 8
test_bin=$(find build-verify -type f -name ctranslate2_test -print -quit)
test -x "$test_bin"
"$test_bin" tests/data --gtest_list_tests | grep -i softmax
"$test_bin" tests/data --gtest_filter='*SoftMax*'
```

Verify a nonzero CUDA test count in the log. Inspect parameter names and skipped tests. Run the full C++ suite as a separate regression check. Capture the actual shared library path and checksum for each test binary and Python process. Check the requested CUDA device and resolved compute type. Reject accidental use of the installed wheel or CPU inference.

- [ ] Save GPU name, SM, driver, CUDA runtime, compiler, clocks, power limit, temperature, memory use and competing processes. Pin model and dataset revisions, checksums, tokenizer, normalization, feature extraction settings and seed 42. Save the ordered clip manifest. Build and profile outside the timing window.

## 2. Prove the operator is correct

Extend the parameterized tests beside `OpDeviceFPTest.SoftMax` in `tests/ops_test.cc`. Test through the public operator as well as the standalone kernel. The existing five-column example never exercises the candidate. Keep a small fixed subset in regular CI and run the larger matrix separately.

| Case | Inputs | Expected path |
|---|---|---|
| Dispatch edges | Widths 1, 31, 32, 1,023, 1,024, 2,049, 4,096 | Existing implementation |
| Eligible FP16 | 1,025, 1,055, 1,056, 1,057, 1,499, 1,500, 1,501, 1,536, 2,047, 2,048 | Persistent on unmasked CUDA softmax |
| Block tails | 1, 2, 3, 4, 5, 7, 8, 9, 31, 33, 1,027 rows | Last block may have idle warps |
| Real attention | [1,16,1500,1500] and [1,20,1500,1500], then batch 2 if memory permits | 24,000 and 30,000 rows at batch 1 |
| Fallbacks | FP32, BF16 when supported, log-softmax, length masks at widths 1,025, 1,500 and 2,048 | Existing implementation |
| Empty and invalid | Zero width, zero rows, mismatched length count | Check public contract and baseline separately. Record pre-existing failures |
| Aliasing | Separate buffers and in-place output, odd widths, adjacent rows with different peaks | Same probabilities with no cross-row writes |

- [ ] Compare against a stable FP64 reference using the **FP16-rounded inputs**. Subtract each row maximum before exponentiation, sum in FP64 and divide. Accumulate output sums in FP64. Compare against both A and the reference. Report max and p99 absolute error, row-sum drift, worst row and column, seed and input range.
- [ ] Cover zeros, uniform logits, increasing and decreasing ramps, repeated maxima, near ties, adjacent FP16 values, one dominant value, alternating ±65504, tiny values, and seeded normal draws with standard deviations 0.1, 1, 6 and 20. Move the peak across lane 31/32 and the final valid column. Test negative infinity padding with at least one finite logit.
- [ ] For finite rows propose maximum absolute error ≤0.0005, row-sum error ≤0.001 and finite probabilities in [0,1]. Investigate every violation before changing tolerances. Compare extreme tails with absolute error. Test NaN, positive infinity and all-negative-infinity rows separately against A's classification and documented behavior.
- [ ] Verify permutation and constant-shift invariance within tolerance using exactly representable shifts. Test masks with lengths 0, 1, width−1 and width, including mixed rows. Require masked positions to stay zero for ordinary softmax. Compare untouched fallback outputs with A bitwise on the same GPU where deterministic.
- [ ] Add a sensitivity check in a disposable build. Force a wrong tail bound and confirm the last-column test fails. Disable the dispatch and confirm the profiler check detects the missing kernel. Discard those builds.

## 3. Check execution and memory safety

- [ ] Trace one eligible and one excluded input per guard. Expect `persistent_softmax` with 32 × 4 threads and ceil(rows / 4) blocks only for nonempty, unmasked CUDA FP16 softmax with 1,025–2,048 columns. Confirm the kernel appears in real Whisper encoder traces. Record whether fused attention bypasses it.
- [ ] Run the focused tests under Compute Sanitizer. Include partial blocks, in-place calls and back-to-back launches on independent streams. Synchronize before reading results and check launch errors. Require zero new diagnostics. Reproduce any pre-existing issue on A.

```bash
for tool in memcheck initcheck racecheck synccheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 \
    "$test_bin" tests/data --gtest_filter='*SoftMax*' || exit 1
done
```

- [ ] Check guard regions around outputs and verify input immutability out of place. Stress repeated calls with changing shapes and concurrent model workers. Inspect indexing for overflow and ensure inactive warps cannot participate in a shuffle with a partial active mask.
- [ ] Collect compiler register count, spills and local memory for the integrated kernel. If available, capture occupancy, memory traffic and launch count with Nsight Compute. Use CUDA events for isolated timings. Keep sanitizer and profiler results separate from throughput measurements.

## 4. Measure speed and transcription quality

1. **T4 smoke test.** Reuse the 13 clips in [the English manifest](https://github.com/jordimas/ct2-eval/blob/9533f64/competitors/whisper/data/en_us/ref.tsv). Run medium and large-v3, INT8_FLOAT16 and FLOAT16, batch 1, two host threads, one worker, beam 5. Verify the tokenizer prompt, no timestamps, language and sampling settings match. Compare baseline token IDs and WER to the previous run before interpreting deltas.
2. **Kernel sweep.** Measure 4, 128, 1,024, 24,000 and 30,000 rows at widths 1,024, 1,025, 1,500, 2,048 and 2,049. Warm up 20 launches and time at least 100 with CUDA events on the same stream. Reuse allocations, restore in-place inputs outside the timer, and report median and p95. Include small row counts because the port has no minimum row threshold.
3. **Encoder and generation.** Time encoder-only, generation from identical precomputed features and full audio-to-text separately. Synchronize at both boundaries and state whether host transfers are included. For continuity, time eight encoder calls after two warm-ups on clip 1675 and one complete pass after a generation warm-up. Exclude model loading. Add beam 1 and batch 2 or 4 when memory permits. Run one other model with a confirmed eligible softmax and one workload that never enters the new path.
4. **Pairing.** Run at least five A/B pairs per primary configuration, alternating AB and BA, in fresh processes. If comparing C, rotate ABC, BCA, CAB and repeat in reverse order. Record every raw duration, output length, audio duration, real-time factor, median audio seconds per second, peak VRAM and paired percentage change. Report variability and rerun noisy cases. Never drop a slow sample without documenting the reason and repeating its entire pair.
5. **Quality.** Use pinned, disjoint FLEURS test subsets covering English, Spanish, German, Arabic and a language without whitespace boundaries. Start with 100 clips per language and expand if the effect remains uncertain. Include silence, noise, short utterances, long audio, chunk boundaries and repeated speech. Use identical normalization for both builds, corpus WER for space-delimited languages and CER where appropriate. Report by model, language, precision and beam. Keep empty references separate and measure hallucinations on silence.
6. **Investigate drift.** Save token IDs and normalized text by clip. For changed outputs, compare encoder cosine similarity, maximum absolute difference, first divergent token, top-two logit margin under a shared prefix and termination reason. Check repeatability across runs. Use paired utterance bootstrap intervals with 10,000 resamples and seed 42, recomputing corpus error rates per resample. Preserve language strata. Equal aggregate WER alone cannot establish equivalence.

## 5. Limited-hardware strategy

| Priority | Environment | Evidence to request |
|---|---|---|
| Local | T4, SM 75 | Complete operator matrix, sanitizers, performance pairs and multilingual quality |
| First external run | L4 (Ada) or A100 (Ampere) | Build, dispatch, accuracy, small and large row timings, both Whisper models |
| Additional coverage | RTX 4090 (Ada) or H100 (Hopper) | Register pressure, throughput, precision and fused-attention bypass |
| Compatibility | Supported CUDA toolkit endpoints, CPU-only and HIP builds | Compile guards and existing fallback tests. Keep non-CUDA runs out of CUDA performance results |

### Minimum second-GPU check

The [V100 run](testing_results_v100.md) covered the focused CUDA suite, FP64 reference, small and large row sweeps, resource counters, Whisper dispatch traces, and five alternating WAV-to-text pairs per model and precision. The production build had fused attention disabled. Additional architectures can use the same checks for comparison.

Provide external testers the exact patch, base SHA, test diff, build flags, model hashes, manifest and result schema. Ask for GPU and driver metadata, pass/skip counts, paired times and per-clip error counts. Label untested devices explicitly. Compile-only checks do not validate runtime behavior.

## 6. Proposed decision criteria

- **Correctness** — all eligible and fallback checks pass, no new sanitizer findings, no invalid launches and no unexplained nonfinite values. Block rollout on reproducible failures.
- **Quality** — predeclare a noninferiority margin before examining the expanded corpus. A starting proposal is an upper 95% paired confidence bound of +0.2 percentage points for the aggregate error-rate increase per metric and +0.5 points per language. If the interval crosses the margin, expand the sample or report uncertainty. Review systematic deletions, hallucinations and early termination separately.
- **Performance** — target at least 5% lower median generation time on both T4 INT8 models. Investigate repeatable slowdowns above 2% on other primary workloads or fallback paths. For small rows, consider a measured dispatch guard if the one-warp path loses consistently.
- **Choice of implementation** — compare B with C if available on equal inputs. Prefer the design with the best supported combination of correctness, coverage, speed and maintenance cost. Upstream precedent alone does not validate this port. Keep the original path available until unresolved cases are understood.
- **Handoff** — attach raw timings, build logs, test and sanitizer summaries, quality deltas, confidence intervals, changed clip IDs, profiling evidence, unsupported cases and a rollback procedure. Reverting the isolated patch and rebuilding should restore A. Publish only verified measurements.
