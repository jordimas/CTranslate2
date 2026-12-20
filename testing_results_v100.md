# CTranslate2 4.9.4 Whisper on the Tesla V100

A is master at `0c906569`. B is `perf/cuda-persistent-softmax` at `927ad311`. Both were compiled in manylinux_2_28 with CUDA 12.8 and the production Linux x86-64 wheel settings. The build also enabled the C++ test target.

Inference ran on a Tesla V100-SXM2-16GB (SM 70) with NVIDIA driver 550.90.07 and cuBLAS 12.8.5. The harness verified the loaded build library for each process. Five fresh-process pairs per configuration alternated AB and BA. The timed region included WAV loading, feature extraction, CUDA encoding and generation, and decoding to text. Model loading, one warm-up clip, and WER scoring were outside the timer. Runs used batch 1, beam 5 and the same 13 English FLEURS clips as the previous T4 run.

The [English test manifest](https://github.com/jordimas/ct2-eval/blob/9533f64/competitors/whisper/data/en_us/ref.tsv) contains 117.980 seconds of audio.

## WAV to text

| Model | Precision | A median (s) | B median (s) | Time saved | Paired wins | WER A → B | Peak VRAM A → B (MiB) |
|---|---|---:|---:|---:|---:|---|---:|
| medium | int8_float16 | 3.728 | 3.551 | +4.74% | 5/5 | 4.76% → 5.10% | 1251 → 1251 |
| medium | float16 | 3.077 | 2.952 | +4.03% | 5/5 | 4.08% → 4.08% | 2083 → 2083 |
| large-v3 | int8_float16 | 5.177 | 4.948 | +4.43% | 5/5 | 5.10% → 4.76% | 2113 → 2115 |
| large-v3 | float16 | 4.394 | 4.410 | -0.35% | 2/5 | 4.76% → 4.76% | 3681 → 3681 |

<details>
<summary>Elapsed seconds by pair</summary>

| Model | Precision | Build | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pair 5 |
|---|---|---|---:|---:|---:|---:|---:|
| medium | int8_float16 | A | 3.7464 | 3.7279 | 3.6923 | 3.7371 | 3.6865 |
| medium | int8_float16 | B | 3.4895 | 3.5236 | 3.6371 | 3.5513 | 3.5739 |
| medium | float16 | A | 3.0617 | 3.0947 | 3.0765 | 3.0846 | 3.0649 |
| medium | float16 | B | 2.9570 | 2.9559 | 2.9525 | 2.9326 | 2.9227 |
| large-v3 | int8_float16 | A | 5.2218 | 5.1773 | 5.2207 | 5.1316 | 5.1248 |
| large-v3 | int8_float16 | B | 4.9482 | 4.9788 | 4.9893 | 4.9049 | 4.8796 |
| large-v3 | float16 | A | 4.4324 | 4.3908 | 4.3922 | 4.3942 | 4.4082 |
| large-v3 | float16 | B | 4.4127 | 4.4120 | 4.4097 | 4.4081 | 4.4029 |

</details>

Throughput ranged from 22.79× to 38.35× real time on master and 23.84× to 39.96× on the branch. All outputs repeated across the five runs for each build and configuration.

## Encoder and generation

Encoder measurements used eight timed calls on the same clip after two warm-ups in each fresh process. Generation used precomputed features. The workload labels identify beam size and batch size in that order.

| Model | Precision | Workload | A median (ms) | B median (ms) | Time saved |
|---|---|---|---:|---:|---:|
| medium | int8_float16 | Encoder (one clip) | 63.345 | 53.216 | +15.99% |
| medium | int8_float16 | runs-5-1 | 3586.800 | 3473.120 | +3.17% |
| medium | int8_float16 | runs-1-1 | 3233.320 | 3111.860 | +3.76% |
| medium | int8_float16 | runs-5-2 | 2620.040 | 2494.070 | +4.81% |
| medium | float16 | Encoder (one clip) | 52.090 | 41.952 | +19.46% |
| medium | float16 | runs-5-1 | 2956.440 | 2857.570 | +3.34% |
| medium | float16 | runs-1-1 | 2563.830 | 2442.120 | +4.75% |
| medium | float16 | runs-5-2 | 2126.320 | 2024.600 | +4.78% |
| large-v3 | int8_float16 | Encoder (one clip) | 107.274 | 89.915 | +16.18% |
| large-v3 | int8_float16 | runs-5-1 | 5103.340 | 4905.610 | +3.87% |
| large-v3 | int8_float16 | runs-1-1 | 4683.110 | 4481.080 | +4.31% |
| large-v3 | int8_float16 | runs-5-2 | 3969.950 | 3781.880 | +4.74% |
| large-v3 | float16 | Encoder (one clip) | 89.003 | 72.094 | +19.00% |
| large-v3 | float16 | runs-5-1 | 4303.920 | 4334.540 | -0.71% |
| large-v3 | float16 | runs-1-1 | 3641.650 | 3469.630 | +4.72% |
| large-v3 | float16 | runs-5-2 | 3274.750 | 3184.660 | +2.75% |

## Operator performance

The kernels used FP16, unmasked rows, and out-of-place output. The sweep paired builds in AB, BA, AB order. Each shape used 20 warm-up launches and 100 CUDA-event samples per process. The median and p95 columns report the median of the three corresponding per-process statistics.

At width 1,500, the candidate saved 48.2–48.8% at 24,000 and 30,000 rows. It took 2.91× as long at 128 rows. The 1,024- and 2,049-column fallback medians matched to within one event tick across the repeated sweep. At 1,024 rows, the result depended on width.

| Rows | Width | A median (µs) | B median (µs) | A p95 (µs) | B p95 (µs) | Paired time saved |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 1024 | 7.17 | 7.17 | 7.17 | 7.17 | +0.0%, +0.0%, +0.0% |
| 4 | 1025 | 7.17 | 12.29 | 8.19 | 12.29 | -71.4%, -71.4%, -71.4% |
| 4 | 1500 | 8.19 | 15.36 | 9.22 | 16.38 | -87.5%, -87.5%, -87.5% |
| 4 | 2048 | 8.19 | 18.94 | 9.22 | 19.46 | -131.3%, -125.0%, -131.3% |
| 4 | 2049 | 9.22 | 9.22 | 9.22 | 9.22 | +0.0%, +0.0%, +0.0% |
| 128 | 1024 | 9.22 | 9.22 | 10.24 | 10.24 | +0.0%, +0.0%, +0.0% |
| 128 | 1025 | 9.22 | 26.62 | 10.24 | 26.62 | -188.9%, -188.9%, -188.9% |
| 128 | 1500 | 11.26 | 32.77 | 12.29 | 33.79 | -190.9%, -190.9%, -190.9% |
| 128 | 2048 | 12.29 | 40.96 | 12.29 | 40.96 | -233.3%, -233.3%, -233.3% |
| 128 | 2049 | 12.29 | 12.29 | 13.31 | 13.31 | +0.0%, +0.0%, +0.0% |
| 1024 | 1024 | 20.48 | 20.48 | 21.50 | 21.50 | +0.0%, +0.0%, +0.0% |
| 1024 | 1025 | 21.50 | 30.72 | 21.50 | 31.74 | -50.0%, -42.9%, -42.9% |
| 1024 | 1500 | 36.86 | 36.86 | 36.86 | 37.89 | +0.0%, -1.4%, +0.0% |
| 1024 | 2048 | 40.96 | 51.20 | 41.98 | 52.22 | -25.0%, -25.0%, -25.0% |
| 1024 | 2049 | 43.01 | 43.01 | 44.03 | 44.03 | +0.0%, +0.0%, +0.0% |
| 24000 | 1024 | 316.42 | 316.42 | 317.44 | 317.44 | +0.0%, +0.0%, +0.0% |
| 24000 | 1025 | 336.90 | 301.06 | 336.90 | 303.10 | +10.5%, +10.6%, +10.6% |
| 24000 | 1500 | 747.52 | 387.07 | 747.52 | 389.12 | +48.2%, +48.2%, +48.2% |
| 24000 | 2048 | 758.78 | 448.51 | 759.81 | 451.58 | +40.9%, +40.9%, +40.9% |
| 24000 | 2049 | 803.84 | 803.84 | 804.86 | 804.86 | +0.0%, +0.0%, +0.0% |
| 30000 | 1024 | 393.22 | 394.24 | 394.24 | 394.24 | +0.0%, +0.0%, -0.3% |
| 30000 | 1025 | 417.79 | 371.71 | 418.82 | 373.76 | +11.0%, +11.0%, +11.0% |
| 30000 | 1500 | 932.86 | 477.18 | 932.86 | 480.26 | +48.8%, +48.8%, +48.8% |
| 30000 | 2048 | 947.20 | 551.94 | 948.22 | 555.01 | +41.7%, +41.7%, +41.7% |
| 30000 | 2049 | 1002.50 | 1002.50 | 1003.52 | 1003.52 | +0.0%, +0.0%, +0.0% |

## Correctness and memory safety

- Both builds passed all 25 focused tests, including 19 CUDA tests. The full C++ suite recorded 673 passes and the same 11 skips on each build.
- Both builds passed 242 operator shape cases. Candidate FP16 output had a maximum absolute error of 0.000244115 versus FP64, worst per-case p99 absolute error of 0.0000382095, and maximum row-sum drift of 0.000487804. The reference used FP16-rounded inputs.
- The byte comparison initially included an allocator timestamp. Removing that log record yielded bitwise-identical fallback outputs and identical nonfinite classifications. The harness covered masks, log-softmax, FP32 and BF16 operator fallback, invariance, input immutability, invalid length count and concurrent calls.
- Memcheck, initcheck, racecheck and synccheck reported zero errors or hazards on both builds. The instrumented suite excluded the 8.6 GB row-offset test, which passed in the regular suite. The candidate also passed the concurrent supplemental checks under all four tools.
- The guard-region test passed. The deliberately incorrect tail bound failed the sensitivity test at width 1,025.
- The candidate kernel used 79 registers per thread with zero stack and local memory on SM 70. The initial operator trace captured eligible launches with 32 × 4 threads per block and the expected grid sizes.

## CUDA dispatch and model traces

Nsight Systems captured 240 persistent softmax launches across ten Whisper medium encoder calls and 320 across ten large-v3 calls. The candidate's eligible five-row probe launched a grid of two blocks with 32 × 4 threads. The lower and upper width checks, FP32, log-softmax, masked and empty inputs all took their existing paths. The reference build's eligible-shape probe used the existing kernel. The production recipe disabled fused attention.

The FP16 Marian transliteration encoder fixture used five alternating pairs at both widths. For 1,500 input tokens, the candidate trace captured six persistent softmax launches per encoder call and median latency went from 4.565 to 3.016 ms. For 128 tokens, the trace used the existing softmax kernels and median latency was 0.768 to 0.777 ms. These encoder timings include the device-to-host copy used to synchronize.

Nsight Compute measured the 24,000 × 1,500 case at 93.88% achieved occupancy and 180.64 GB/s memory throughput on A, and 36.07% and 504.69 GB/s on B. A five-row candidate launch achieved 3.98% occupancy. These counter captures used administrator access and the CUB caching allocator because of the profiler's runtime and driver restrictions. Timed runs used the default asynchronous allocator.

## Multilingual quality

Each model and precision ran beam 5 and beam 1 with batch 4 on 100 clips per language. The four-language WER pool covers English, Spanish, German and Arabic. These clips and the Mandarin set were disjoint from the short WAV-to-text sample. Mandarin uses CER. The intervals use 10,000 paired utterance bootstrap replicates with seed 42 and language strata for pooled WER.

| Model | Precision | Beam | Metric | Clips | A (%) | B (%) | B − A (pp) | 95% paired CI (pp) |
|---|---|---:|---|---:|---:|---:|---:|---|
| medium | int8_float16 | 5 | WER | 400 | 7.689 | 7.430 | -0.259 | [-0.488, -0.034] |
| medium | int8_float16 | 5 | Mandarin CER | 100 | 12.906 | 13.989 | +1.083 | [-0.244, +2.891] |
| medium | int8_float16 | 1 | WER | 400 | 8.174 | 8.253 | +0.079 | [-0.169, +0.355] |
| medium | int8_float16 | 1 | Mandarin CER | 100 | 12.165 | 12.137 | -0.028 | [-0.244, +0.194] |
| medium | float16 | 5 | WER | 400 | 7.531 | 7.542 | +0.011 | [-0.023, +0.046] |
| medium | float16 | 5 | Mandarin CER | 100 | 13.077 | 13.162 | +0.085 | [+0.000, +0.270] |
| medium | float16 | 1 | WER | 400 | 8.106 | 8.072 | -0.034 | [-0.078, +0.000] |
| medium | float16 | 1 | Mandarin CER | 100 | 12.336 | 12.650 | +0.313 | [+0.000, +0.989] |
| large-v3 | int8_float16 | 5 | WER | 400 | 5.592 | 5.513 | -0.079 | [-0.161, -0.011] |
| large-v3 | int8_float16 | 5 | Mandarin CER | 100 | 7.066 | 6.838 | -0.228 | [-0.959, +0.384] |
| large-v3 | int8_float16 | 1 | WER | 400 | 5.592 | 5.524 | -0.068 | [-0.168, +0.034] |
| large-v3 | int8_float16 | 1 | Mandarin CER | 100 | 7.179 | 7.436 | +0.256 | [-0.146, +0.838] |
| large-v3 | float16 | 5 | WER | 400 | 6.144 | 6.144 | +0.000 | [+0.000, +0.000] |
| large-v3 | float16 | 5 | Mandarin CER | 100 | 7.493 | 7.607 | +0.114 | [+0.000, +0.362] |
| large-v3 | float16 | 1 | WER | 400 | 5.569 | 5.614 | +0.045 | [+0.000, +0.113] |
| large-v3 | float16 | 1 | Mandarin CER | 100 | 7.094 | 7.094 | +0.000 | [+0.000, +0.000] |

The medium INT8/FP16 beam-1 WER interval extends above the plan's proposed +0.2 percentage point margin. In the largest Mandarin changes, the candidate emitted traditional characters for references written in simplified characters. In a secondary check that converted both outputs and references to simplified characters with ICU 78, medium INT8/FP16 beam-5 CER changed from 8.917% to 8.632%. The table above preserves the primary scorer and original character forms.

On the 13-clip WAV-to-text smoke test, medium INT8/FP16 gained one word error on clip 1855 and large-v3 INT8/FP16 lost one on clip 1776. The two remaining transcript changes were punctuation. Each configuration produced identical token sequences across its own five repetitions.

The four changed English clips all ended with EOS. At their first divergent token under a shared prefix, a greedy probe captured top-two logit margins for each build. Encoder cosine similarity was 0.998322–0.999170. The maximum absolute encoder differences ranged from 5.078 to 27.076 across these clips.

## Reproduction

Both Release builds used GCC 14.2.1, CUDA 12.8.93 and the manylinux_2_28 x86-64 [wheel build recipe](python/tools/prepare_build_environment_linux.sh). The build used MKL 2025.3.1, oneDNN 3.1.1, Open MPI 4.1.6, dynamic CUDA loading, and the wheel's full architecture list. The validation enabled the C++ test executable with `-DBUILD_TESTS=ON` and used the same test sources for both builds.

The CUDA architecture list was `53-real;60-real;61-real;70-real;75-real;80-real;86;100-real;120-real`. The C++ flag was `-msse4.1`, and the CUDA flag was `-Xfatbin=-compress-all`.
