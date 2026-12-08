# CPU caching allocator

## Allocators supported by CTranslate2

CTranslate2 chooses the allocator for each tensor's device. For CPU tensors, the wheel's
MKL build setting selects the base allocator, even on a machine that uses oneDNN for INT8 GEMM.

| Device | Allocator | How it is selected |
|---|---|---|
| CPU with MKL | `MklAllocator` | A build with `WITH_MKL=ON` uses `mkl_malloc` and `mkl_free` with 64-byte alignment. |
| CPU without MKL | `AlignedAllocator` | Uses `posix_memalign` and `free` on POSIX, or `_aligned_malloc` and `_aligned_free` on Windows. Alignment is 64 bytes. |
| CPU cache added by PR #13 | `CachingAllocator` | Wraps the compiled CPU base allocator. `CT2_CPU_ALLOCATOR_CACHE_MB=0` uses the base directly. A positive value sets the cache cap in MiB. The PR defaults to 512 MiB on macOS and 0 on Linux and Windows. |
| NVIDIA CUDA | `cuda_malloc_async` or `cub_caching` | Defaults to CUDA's stream-ordered allocator with CUDA 11.2+ and memory-pool support on every visible GPU. Otherwise it uses CUB. Select with `CT2_CUDA_ALLOCATOR`. |
| AMD ROCm/HIP | `cub_caching` (hipCUB) or `cuda_malloc_async` (HIP runtime) | Defaults to hipCUB. The async option uses `hipMallocAsync` on supported non-Windows builds and devices. |
| Apple Metal/MPS | `MPSAllocator` | Allocates shared-storage Metal buffers and releases them through the MPS backend. |

The comparisons below change the CPU cache. A GPU run can also allocate host tensors through
the CPU allocator. [CPU implementation](src/cpu/allocator.cc) · [CUDA and HIP implementation](src/cuda/allocator.cc) · [Metal implementation](src/mps/allocator.mm)

## Problem

CTranslate2 allocates a fresh `StorageView` for every op output, and the CPU allocator was a bare
`mkl_malloc`/`mkl_free` (or `posix_memalign`/`free` without MKL). Decoding one token allocates and
frees many temporaries, some large (for Whisper, the `[heads, 1500, 1500]` fp32 attention scores and the
fp32 cross-attention tensors). On macOS, `free` of a large block goes to libmalloc `free_medium` ->
`madvise`, which returns the pages to the OS. The next allocation page-faults them back in. Profiling
(macOS `sample`) showed this as a large share of decode and encode time.

## Change

`CachingAllocator` wraps the existing allocator (`MklAllocator` or `AlignedAllocator`):

- Blocks >= 16 KB are kept on a free list per size when freed, and reused by the next allocation of the same size.
  Smaller blocks pass straight through to the base allocator.
- Sizes are rounded up to 4 steps per power of two (worst-case waste 25%, mean about 9%), so tensors that
  grow a little each step (KV cache, growing sequences) still hit the same bucket.
- The block size is stored in a 64-byte header in front of the user pointer (keeps 64-byte alignment), so
  `free` needs no lookup table.
- The cache is bounded: `CT2_CPU_ALLOCATOR_CACHE_MB` (512 MiB by default on macOS). Blocks freed beyond the cap go to the
  base allocator. `0` disables the cache and `get_allocator<Device::CPU>()` returns the base allocator directly (no header, no rounding).
  Default: 1024 on macOS, 0 elsewhere (the Linux measurements below showed no speedup and +0.6-0.9 GB RSS).
- `clear_cache()` releases all cached blocks, then calls the base `clear_cache()`.
- One mutex protects the free lists. It is only taken for blocks >= 16 KB.
- Built on all platforms. Linux and Windows users opt in with `CT2_CPU_ALLOCATOR_CACHE_MB=512` (or another value).

Not covered: no splitting or coalescing (unlike ONNX Runtime's BFC arena), no per-thread caches.

## Measuring CPU allocator reuse and memory

Set `CT2_CPU_ALLOCATOR_TRACE` to a separate output file for each diagnostic process, before its
first CPU tensor allocation. CT2 records successful buffer requests, real cache hits and backing
allocations, the disposition of each freed block (cached, small, model load, cap, cache metadata
allocation failure, or cache off), and explicit cache clears. The trace serializes allocator
calls and writes synchronously. Use a separate run with tracing disabled to time inference.

`tools/allocator/replay.py` verifies the recorded decisions at the observed cap and replays the
same ordered requests at 0, 64, 128, 256, 512, and 1,024 MiB. Its JSON gives totals and size-class
breakdowns for requests and bytes, eligible hit rates by count and requested bytes,
base allocations and frees, cap rejections, blocks left idle, and misses with a larger block idle.
A cache hit avoids one call to the backing allocator. Reserving within a live tensor's existing
capacity causes no allocator event.

Memory figures count each live backing buffer once, including a shared buffer with several views.
`peak_live_requested` sums the originally requested capacities of simultaneously live buffers.
`peak_live_block` includes the CT2 header and size-class rounding when caching is active.
`peak_allocator_held` is the maximum simultaneous sum of live and cached block bytes.
Peak process RSS also includes the runtime and other allocations. All byte counts sent to the
base allocator describe requests made by CT2, irrespective of how MKL or the system heap serves them.

With `--try-next-class`, the replay also tries the next larger size class after an exact miss,
keeps the entire borrowed block and returns it to its original class on free. This is a simulation.
The production policy uses exact classes and returns a newly freed block to the base allocator
when the cap is full. Previously cached blocks stay available until reused or explicitly cleared.

Run the local sweep with a Python environment containing faster-whisper and the instrumented
CT2 library. On Windows the benchmark uses psutil for peak working set. The driver uses fresh
processes, checks output tokens, separates load, warm-up and inference in the diagnostic traces,
and interleaves untraced timing trials across caps. The output includes raw traces, per-phase
size-class reports, individual timings, and `results.html` with median real-time factors and
peak RSS by model and cap. Repeated sweeps into an existing directory use a fresh run subdirectory.

```sh
python tools/allocator/sweep_whisper.py --small /models/whisper-small \
  --medium /models/whisper-medium --audio english.wav --threads 8 --output whisper-stats
```

## Local Whisper small and medium CPU measurements

AMD Ryzen AI MAX+ PRO 395, eight pinned physical cores, one worker, INT8 weights and FP32
activations, greedy English decoding, no VAD or timestamps. Both multilingual models processed
the same 30 seconds of 16 kHz LibriSpeech audio. Each timing process ran one warm-up and two
measured transcriptions. The table gives medians across three fresh, interleaved processes.
Traces were collected separately. Output tokens matched across all caps for each model.

| Cap (MiB) | Small speed (× real time) | Small peak RSS (MiB) | Small eligible byte hit rate | Medium speed (× real time) | Medium peak RSS (MiB) | Medium eligible byte hit rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 31.36 | 633 | 0.0% | 11.32 | 1,593 | 0.0% |
| 64 | 29.56 | 707 | 36.2% | 10.76 | 1,610 | 31.7% |
| 128 | 29.60 | 738 | 54.8% | 11.66 | 1,610 | 46.1% |
| 256 | 39.16 | 771 | 95.2% | 13.32 | 1,611 | 75.5% |
| 512 | 35.04 | 783 | 100.0% | 13.35 | 1,670 | 98.0% |
| 1024 | 38.55 | 783 | 100.0% | 12.06 | 1,661 | 100.0% |

The smallest tested caps within 5% of the fastest median were 256 MiB for small
and 256 MiB for medium. This criterion applies to this clip and concurrency.
Peak process RSS includes model construction. Timed inference starts after warm-up. Individual
process speeds varied: small at 256 MiB ranged from 11.31× to 39.49×, and medium at 256 MiB
ranged from 8.63× to 13.54×. Separate 256 MiB diagnostic processes reproduced the replayed
allocation counts, cache hits, cap rejections and peak held bytes for both models.

| Model | Live requested after load (MiB) | Peak live requested in inference (MiB) | Peak rounded live in inference (MiB) | Peak live + idle in inference (MiB) | Idle after inference (MiB) |
|---|---:|---:|---:|---:|---:|
| Small | 243 | 378 | 412 | 643 | 378 |
| Medium | 751 | 1,057 | 1,231 | 1,620 | 704 |

The memory table uses the observed 1,024 MiB cache trace. The lower-cap hit rates are trace
replays. At 1,024 MiB all eligible inference requests hit for both models. Whisper small had
7,646 eligible requests out of 74,288 over the two measured passes. Medium had 24,156 out
of 144,922. The remaining requests fell below the cache threshold.

## CPU cache policy experiments at a fixed 1,024 MiB cap

The reference is the exact-size-class CT2 cache over `MklAllocator`, with no per-class
limit and cache admission disabled during model load. The two native alternatives
admit at most 8 or 32 idle blocks per rounded size class. The global cap still applies.
The per-class limit is a single check on free.

Tests ran locally on Linux on the AMD Ryzen AI MAX+ PRO 395. The Gemma workloads used
20 release-gate SQuAD prompts, eight warm-up inputs, batches of up to eight, and two
pinned physical cores per process. Whisper used the same 30-second clip as above and
eight pinned physical cores. INT8 uses FP32 activations. Native latency and RSS are
medians of three fresh uninstrumented processes per setting. Workloads ran concurrently
on separate core sets. Output token hashes matched within each workload and precision.
RSS includes model load and runtime memory. Allocator time is summed across allocation
and free calls in one separate instrumented process per setting and includes model
load and warm-up.

| Workload | Baseline inference (s) | 8 blocks latency | 32 blocks latency | Baseline RSS (MiB) | 8 blocks RSS | 32 blocks RSS | 8 blocks allocator time | 32 blocks allocator time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 3 INT8 | 122.26 | −9.3% | +7.4% | 2,843 | +27.5% | +0.5% | −72.4% | +1.9% |
| Gemma 3 FP32 | 201.34 | −38.2% | −29.5% | 3,439 | −0.9% | +2.4% | Pending | Pending |
| T5Gemma 2 INT8 | 70.80 | −9.8% | −26.2% | 3,044 | −3.0% | +7.4% | +19.7% | +2.6% |
| T5Gemma 2 FP32 | 92.69 | +29.5% | +8.3% | 4,090 | −8.6% | +0.3% | −11.8% | −8.4% |
| Whisper medium INT8 | 3.06 | +5.9% | −7.7% | 1,698 | −5.1% | −2.8% | +16.9% | +23.5% |
| Whisper small INT8 | 0.95 | +0.1% | +1.0% | 783 | −5.0% | <0.1% lower | +5.1% | +10.0% |

Percentages compare each policy with the reference at the same cap. Whisper latency
is per transcription pass. All uninstrumented trials are complete. The Gemma 3 FP32
8-block allocator timing was 358.88 ms. The other two instrumented readings were
pending when this table was recorded. Repeat isolated trials before attributing the
largest latency differences to the cache policy, especially where lifetime allocator
time and inference latency moved in opposite directions.

### Replay screen

Nine alternatives were replayed against the same six allocation traces and exact-class
reference. Replay measures calls and bytes reaching the base allocator and peak
allocator-held capacity. It models cache decisions and provides no timing measurements.

| Candidate | Replay result at 1,024 MiB |
|---|---|
| Maximum 8 idle blocks per class | Base-allocated bytes fell about 97% for Gemma 3 and 61–69% for T5Gemma 2. They rose for both Whisper workloads. |
| Maximum 32 idle blocks per class | Base-allocated bytes fell 41–49% for T5Gemma 2 and 8–12% for Gemma 3. They rose 81% for Whisper medium. |
| Exact lookup followed by the next larger class | Base-allocated bytes fell 77.8% for T5Gemma 2 FP32 and 44.6% for INT8. The change for Gemma 3 was below 1%. |
| Raise the minimum eligible size to 64 KiB, 256 KiB, or 1 MiB | Increased base allocation calls in all six cases. Byte results varied by workload. |
| Reserve 25% or 50% of capacity for blocks at least 4 MiB | Small gains in some cases. The 50% reservation increased base-allocated bytes for both T5Gemma precisions. |
| Evict smaller idle blocks to admit a larger block | Reduced base-allocated bytes for Gemma 3 FP32 by 60.3% while increasing allocation calls by 75.0%. Both measures worsened for T5Gemma. |

At 256 MiB, Gemma 3 reused 86.2% of eligible FP32 requests and 89.8% of eligible
INT8 requests. Those hits served only 3.7% and 6.6% of all requested bytes, respectively.
Use both counters to locate misses and measure inference latency and RSS to choose a
policy. Keep the current global default. Neither per-class limit improved all six
workloads, and more complex policies have only replay evidence.

### Lessons from other inference engines

- **llama.cpp / ggml** plans storage from graph lifetimes. It can reuse a free span after the last consumer and view are finished. [Graph allocator](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-alloc.c)
- **ONNX Runtime** has a best-fit arena with splitting and coalescing. Sequential execution can also reuse a memory pattern for matching input shapes. [Arena implementation](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/framework/bfc_arena.cc), [memory-pattern API](https://onnxruntime.ai/docs/api/c/struct_ort_api.html)
- **OpenVINO CPU** can reuse an inference request's output buffer and switches buffers when the existing storage also backs a live input. [CPU inference request](https://github.com/openvinotoolkit/openvino/blob/master/src/plugins/intel_cpu/src/infer_request.cpp)

For CT2, trace the repeated 20–24 MiB T5Gemma allocation misses to their call sites.
If a small number of short-lived temporaries dominate, try grow-on-demand scratch
storage owned by each worker. Reuse storage only across non-overlapping lifetimes,
and check aliasing, retention after a large request, output equality with variable
shapes and worker counts, and peak RSS. The smallest allocator-only follow-up is
exact lookup followed by one larger class. Retain each block's original capacity
on free and measure the effect on latency and memory before adopting it.

## Results (this machine only)

Intel i9-9880H (AVX2, no AVX512/VNNI), macOS (Darwin 25.5), 8 threads, Whisper int8, greedy, English, no timestamps,
`jfk.wav` (11 s, 25 tokens), medians of 5 interleaved rounds, with a second unmodified build as noise control.

| Model | Total time change vs. the uncached CPU base allocator (implementation unrecorded) |
|---|---|
| base | -21% (496 ms -> 392 ms) |
| small | -16 to -23% (noisier) |
| medium | -12% |

Base-model peak RSS: 981 MB -> 856 MB (lower, because blocks are reused instead of fragmenting).
Noise control differed from the baseline by +0.9%. Transcripts are identical. 367 unit tests pass.

Grain-size and reciprocal-scale changes in `kernels.cc` were also tried and gave no gain; they were dropped.

## Results: Apple M4 Pro (macOS, arm64)

Darwin 24.6.0, 12 cores, Accelerate + ruy, no MKL (`OPENMP_RUNTIME=NONE`, `-mcpu=apple-m4`), base allocator
`AlignedAllocator`. Whisper int8, greedy, English, no timestamps, first 30 s of a podcast clip (about 100 tokens).
A fresh process per run (1 warmup + 3 timed passes), cache off (`CT2_CPU_ALLOCATOR_CACHE_MB=0`), on (1024) and a
second off run as noise control, interleaved over 5 rounds. Medians:

| Model | Baseline · `AlignedAllocator` | Candidate · `CachingAllocator` over `AlignedAllocator` | time change | noise control | peak RSS off -> on |
|---|---|---|---|---|---|
| tiny | 0.269 s | 0.244 s | -9.3% | 0.0% | 427 -> 365 MB |
| small | 0.917 s | 0.832 s | -9.2% | +0.6% | 1125 -> 1153 MB |
| medium | 3.147 s | 3.031 s | -3.7% | -0.2% | 3006 -> 3106 MB |

Generated tokens are identical. The gain is smaller than on the Intel machine and shrinks with model size,
probably because larger models are dominated by GEMM and weight reads. large-v3 was not measured.

## Results: Linux CPU (AMD Ryzen AI Max+ 395)

These Linux measurements were made with the cache compiled in on Linux, before it was restricted to macOS (it is now compiled everywhere but off by default outside macOS).

Build from commit 50097ab57: CPU only, MKL + oneDNN, clang, `OPENMP_RUNTIME=COMP` (base allocator is
`MklAllocator`). Whisper large-v3, first 60 s of `podcast120` (Catalan), greedy, no timestamps,
`cpu_threads=16`. A fresh process per run (1 warmup + 2 timed), cache off (`CT2_CPU_ALLOCATOR_CACHE_MB=0`)
and on (1024) alternated over 3 rounds, so each median covers 6 samples. No noise-control pair.

| compute_type | Baseline · `MklAllocator` | Candidate · `CachingAllocator` over `MklAllocator` | time change | peak RSS off -> on |
|---|---|---|---|---|
| float32 | 15.19 s | 14.91 s | -1.8% | 6.8 GB -> 7.7 GB |
| int8 | 8.10 s | 8.12 s | +0.2% | 3.1 GB -> 3.7 GB |
| int8_float32 | 8.17 s | 8.10 s | -0.9% | 3.1 GB -> 3.7 GB |

Transcripts are identical in all runs. Only float32, int8 and int8_float32 are supported on this CPU.

In this Linux Whisper large-v3 benchmark the cache gives no measurable speedup (all differences within ~2%, within noise) and
costs 0.6-0.9 GB of extra peak RSS. Probable reasons (not profiled): decode time is dominated by weight
reads and GEMM, and glibc already reuses large freed blocks, unlike macOS libmalloc which `madvise`s them back.
For this reason the cache defaults to off outside macOS.

## Linux CPU experiment with caching delayed until after model load

PR #13 at `86385d44`. The original PR ran with a 0 or 1,024 MiB CPU cache. The experimental build used the same 1,024 MiB cap and returned blocks freed while loading a model directly to the backing allocator on that thread. Caching resumed before warm-up.

Linux x86-64 on an AMD Ryzen AI MAX+ PRO 395, using oneDNN INT8, two physical cores, and the CPU release-gate inputs and warm-ups. Each mode ran in six fresh processes. The six blocks covered all six orders of the three modes. Values are medians. RSS after load was read immediately after model construction. Peak RSS covers the process lifetime.

| Workload | CPU allocator | Throughput | RSS after load (MiB) | Peak RSS (MiB) |
|---|---|---:|---:|---:|
| T5Gemma 2 270M–270M | `MklAllocator` (baseline, cache off) | 75.10 tokens/s | 1,861 | 2,500 |
| T5Gemma 2 270M–270M | `CachingAllocator` over `MklAllocator` throughout | 47.64 tokens/s | 2,090 | 3,227 |
| T5Gemma 2 270M–270M | `CachingAllocator` over `MklAllocator` after load | 78.63 tokens/s | 1,898 | 3,350 |
| Whisper tiny | `MklAllocator` (baseline, cache off) | 40.56 × real time | 313 | 450 |
| Whisper tiny | `CachingAllocator` over `MklAllocator` throughout | 48.54 × real time | 460 | 672 |
| Whisper tiny | `CachingAllocator` over `MklAllocator` after load | 48.36 × real time | 314 | 534 |

All 18 T5Gemma runs produced the same 1,123 output tokens on 20 SQuAD prompts. All 18 Whisper runs produced identical normalized transcripts on 20 LibriSpeech clips (19.87% WER). Both tasks used INT8 weights and FP32 activations.

T5Gemma throughput changed by +65.0% versus caching throughout and +4.7% versus caching off. For Whisper those changes were -0.4% and +19.2%. These percentages compare the median rates. T5Gemma 2 270M–270M ranged from +63.1% to +69.2% across the six matched blocks. Whisper tiny ranged from -1.1% to +0.7% across the six matched blocks.

After T5Gemma loaded, the original cache retained 900 MiB in 180 blocks on each of the 5 instrumented runs. The largest retained block was 6 MiB. The delayed cache held zero bytes at that point. After generation both modes had filled approximately 1 GiB of cache. Delaying cache admission changed T5Gemma peak RSS by +123 MiB and Whisper peak RSS by -138 MiB relative to caching throughout.

## Hosted CPU release-gate comparison

Both sides used the wheel from `ae023cb9`. Each cell gives the change in median end-to-end
throughput across three alternating baseline/candidate pairs. Positive values mean faster inference.

| Workload | Linux x86-64 | Linux ARM64 | Windows x86-64 |
|---|---:|---:|---:|
| **Baseline allocator** | `MklAllocator` | `AlignedAllocator` (POSIX) | `MklAllocator` |
| **Candidate allocator** | `CachingAllocator` over `MklAllocator` | `CachingAllocator` over `AlignedAllocator` | `CachingAllocator` over `MklAllocator` |
| Cache cap (baseline → candidate) | 0 → 1,024 MiB after load | 0 → 1,024 MiB after load | 0 → 1,024 MiB after load |
| Whisper tiny FP32 | +7.0% | +4.2% | +12.5% |
| Whisper tiny INT8 | +11.4% | +6.7% | +23.2% |
| Opus-MT FP32 | −0.3% | +0.6% | +9.5% |
| Opus-MT INT8 | +0.3% | −0.5% | +27.0% |
| T5Gemma FP32 | +6.8% | +2.5% | +64.6% |
| T5Gemma INT8 | +9.8% | +6.1% | +101.0% |
| Gemma 3 FP32 | +2.1% | +0.4% | +5.6% |
| Gemma 3 INT8 | +4.9% | +0.9% | +9.8% |

The INT8 rows used FP32 activations. On Linux x86-64, T5Gemma INT8 peak RSS rose from
2,872 to 3,832 MiB (+33.4%). The Windows gate measured throughput only for T5Gemma.
[Linux x86-64 results](https://github.com/jordimas/CTranslate2/actions/runs/47572829211/job/145851525351) · [Linux ARM64 results](https://github.com/jordimas/CTranslate2/actions/runs/47572829211/job/145851525299) · [Windows x86-64 results](https://github.com/jordimas/CTranslate2/actions/runs/47572829211/job/145851525416)

## Results: Linux ROCm GPU (AMD Ryzen AI Max+ 395, Radeon 8060S)

Same machine and workload as above (cache compiled in, as noted there), but a ROCm build (`build_amd.sh`, MKL + oneDNN) with `device="cuda"`. Only
the CPU allocator (host-side tensors) is affected by the cache; GPU memory uses a different allocator.
Cache off/on alternated over 3 rounds, a fresh process per run, 3 timed passes after 1 warmup, so each median
covers 9 samples. No noise-control pair.

| compute_type | Baseline · `MklAllocator` | Candidate · `CachingAllocator` over `MklAllocator` | time change | peak RSS off -> on |
|---|---|---|---|---|
| float32 | 16.69 s | 16.69 s | 0.0% | 6.2 GB -> 7.1 GB |
| float16 | 7.96 s | 7.96 s | 0.0% | 3.2 GB -> 3.2 GB |
| bfloat16 | 8.15 s | 8.11 s | -0.6% | 3.6 GB -> 3.4 GB |
| int8 | 7.78 s | 7.83 s | +0.6% | 3.2 GB -> 3.8 GB |
| int8_float32 | 9.53 s | 9.54 s | +0.1% | 3.2 GB -> 3.8 GB |
| int8_float16 | 7.78 s | 7.74 s | -0.5% | 3.2 GB -> 3.8 GB |
| int8_bfloat16 | 7.92 s | 7.95 s | +0.4% | 3.2 GB -> 3.8 GB |

Transcripts are identical in all runs. All differences are within +-0.6% (noise; the sign flips between
compute types). Peak RSS rises by 0.6-0.9 GB for float32 and the int8 types, and is unchanged or slightly
lower for float16/bfloat16 (not checked against noise). Conclusion: no speed benefit on ROCm.

## Not measured

- Windows peak RSS.
- drama3 (the benchmark script is CUDA/ROCm only; the model is 46 GB).
- Per-token decode time, `MALLOC_MMAP_THRESHOLD_` and jemalloc comparisons on Linux.
- AMX-specific comparisons.
- Multi-threaded servers with several models or many concurrent translators (cache is process-wide).
- Peak memory under variable-length batches.

## How to benchmark on another machine

The cache is built everywhere; it is off by default outside macOS. Run the same workload twice, changing only the environment variable:

```
CT2_CPU_ALLOCATOR_CACHE_MB=0    python bench.py   # baseline (base allocator)
CT2_CPU_ALLOCATOR_CACHE_MB=512 python bench.py   # caching
```

Alternate the two runs several times, take medians, and run the baseline twice to measure noise.
Record total time, per-token decode time and peak RSS (`resource.getrusage(...).ru_maxrss`; bytes on
macOS, KB on Linux). Check that the transcripts match. Also try `MALLOC_MMAP_THRESHOLD_=33554432` (Linux,
without the patch's cache) and `LD_PRELOAD=libjemalloc.so`, to see how much of the gain a system
allocator already gives.

## Expectation for Linux and Windows

Compiled but off by default. For reference, the earlier reasoning:

- Linux/glibc: moderate at best. Blocks under 32 MB are probably already reused by glibc. The large
  attention score tensors can exceed it, and glibc trims the heap on free, so some gain is plausible.
  This needs measuring.
- Windows wheels built with MKL use `MklAllocator`. The hosted comparison above measures the gain for those wheels. Windows builds without MKL use `_aligned_malloc` and have separate performance characteristics.
- Wherever the system allocator already caches, the cost of the patch is just the mutex and the header.

## Risks

- Memory held in the cache is not returned to the OS until the cap is hit or `clear_cache()` is called.
  Lower `CT2_CPU_ALLOCATOR_CACHE_MB` for memory-constrained deployments.
- Process-wide cache: with many models loaded, the cap is shared, not per model.
- Rounding wastes up to 25% of each cached block.
