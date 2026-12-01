# CPU softmax: fuse exp and sum (4 passes -> 3)

`cpu::softmax` (non-log) used to run `max`, `exp -> y`, `sum(y)`, `y *= 1/sum`. The `exp` and `sum`
passes are now one loop, inline in `src/cpu/kernels.cc`. Same lane-wise accumulation and horizontal
reduction as before, and the remainder is computed first (partial load/store, vector exp) and added
last as scalars, so the output is **bit-identical** to the 4-pass kernel except for rows of exactly
one vector (8 floats AVX2, 16 AVX512), where the 4-pass kernel summed the lanes sequentially and the
normalization sum can differ by ~1 ulp.

Measured gain (1 thread, Ryzen AI MAX+ 395): ~5-8% for rows >= 4k floats (decoder vocab), neutral
for short rows. Variants rejected: reusing `vectorized_map_reduce_all` (scalar-exp tail: not
bit-identical, up to 0.57x on AVX512 for short rows) and a llama.cpp style per-vector horizontal
reduce into a double (0.7-0.8x here).

## Test plan (run on each machine)

Prereq: build `ctranslate2_test` and `benchmark_ops` for the branch (e.g. `build_cpu.sh`).

1. **Unit tests, every ISA the CPU supports**  
   `CT2_FORCE_CPU_ISA` in {unset, GENERIC, AVX, AVX2, AVX512 (x86), NEON (arm64)}:
   `CT2_FORCE_CPU_ISA=AVX2 ctranslate2_test tests/data --gtest_filter='*SoftMax*'`  
   Forcing an unsupported ISA is rejected by the runtime, skip it on that machine. New tests:
   - `SoftMaxCPUMatchesDoubleReference` / `LogSoftMaxCPUMatchesDoubleReference`: depths 1..70 and
     around 95-97, 127-129, 255-257, 511-513, 1023-1025, 4095-4097, 32000/32001; scales 0.5/3/20.
   - `SoftMaxCPUInPlaceEqualsOutOfPlace`: aliasing x == y gives the same bits.
   - `SoftMaxCPUMaskedMatchesPrefixSoftMax`: lengths 0..131 around vector widths; masked tail is 0,
     prefix equals an unmasked softmax of the prefix, bit-for-bit.
   - `SoftMaxCPUEdgeValues`: uniform, +-1e4, single peak, -inf entries, alternating -inf.
   - `SoftMaxCPURowIndependence`: batched result equals row-by-row (parallel_for partitioning).
2. **Exactness vs the 4-pass kernel**: `tools/benchmark/softmax_exp_sum/run.sh` builds per-ISA
   binaries, runs `verify` (sizes 1..300 and large, 4 scales, -inf rows, memcmp == 0; rows of exactly
   one vector: <= 1e-6 relative) then the
   benchmark. Must print `0 mismatches` for every ISA. Also run it with a different compiler
   (`CXX=clang++`) if available.
3. **Regression**: whole suite `ctranslate2_test tests/data` (attention, translator, layers use
   softmax); additionally with `CT2_FORCE_CPU_ISA=AVX2` and `AVX512`.
4. **Performance A/B** (same machine, master vs branch, pinned, quiet):
   `taskset -c 2 OMP_NUM_THREADS=1 benchmark_ops softmax_sizes cpu` (new op: 4M floats per call at
   depths 64..151936), plus `benchmark_ops softmax cpu` and `masked_softmax cpu` for the small
   attention-like shapes; repeat 3x and take the best. Repeat with default threads. Expect
   >= +5% on depth >= 4096 and within noise (+-3%) below.
5. **End-to-end sanity** (optional): translate/generate with a fixed seed on master and branch;
   outputs (tokens and scores) must be identical because the kernel is bit-exact.
6. **Machines**: record CPU model and ISA in the results. Cover at least one AVX2-only CPU (Intel
   or AMD), one AVX512 CPU (note AMD Zen4/5 vs Intel behave differently), and arm64 (NEON) if
   available, where only tests 1 and 3 and 4 apply (run.sh is x86-only).

## Results

### AMD Ryzen AI MAX+ PRO 395 (Zen 5, AVX2 + AVX512), Linux 7.0, g++ -O3, 2026-12-01

Tests 1 and 3: all pass.
- `CT2_FORCE_CPU_ISA` = unset, AVX, AVX2, AVX512, GENERIC: `--gtest_filter='*SoftMax*'` -> 10/10 passed.
- Full `*Op*:*Layer*:*Translator*`: 244 passed, 1 skipped (`Conv1DGroupNoBiasQuantized`, pre-existing).

Test 2 (bit-exactness, `run.sh`): AVX2 and AVX512 both `3720 rows checked, 0 mismatches`.

Test 4 (standalone micro-benchmark, 1 thread pinned, best of 7, ns/row, speedup vs master).
`h` = working set stays in cache, `c` = 64 MB cycling. Not yet measured with `benchmark_ops`
(master vs branch builds) or with multiple threads.

| rows | AVX2 master | AVX2 fused | speedup | AVX512 master | AVX512 fused | speedup |
|---|---|---|---|---|---|---|
| 7h | 36 | 36 | 1.01x | 14 | 14 | 0.98x |
| 64h | 28 | 28 | 1.02x | 19 | 19 | 1.03x |
| 127h | 68 | 71 | 0.95x | 43 | 44 | 0.98x |
| 512h | 208 | 206 | 1.01x | 119 | 120 | 0.99x |
| 512c | 226 | 226 | 1.00x | 158 | 150 | 1.05x |
| 1000h | 393 | 386 | 1.02x | 251 | 241 | 1.04x |
| 1000c | 502 | 435 | 1.15x | 355 | 393 | 0.90x |
| 4096h | 1634 | 1534 | 1.07x | 927 | 882 | 1.05x |
| 4096c | 2005 | 1953 | 1.03x | 1423 | 1307 | 1.09x |
| 32000h | 12608 | 11874 | 1.06x | 7146 | 6694 | 1.07x |
| 32000c | 15503 | 14532 | 1.07x | 11488 | 10549 | 1.09x |
| 151936h | 62114 | 58364 | 1.06x | 35070 | 33307 | 1.05x |
| 151936c | 73639 | 70110 | 1.05x | 51404 | 47463 | 1.08x |

Conclusion on this machine: +5-9% for rows >= 4096, within noise (+-5%) for shorter rows.
The 1000c AVX512 point (0.90x) was not reproducible against the earlier run (1.00x/0.99x) and
is treated as noise; recheck on other machines.

Rejected variants on the same machine (same benchmark): scalar-exp tail via
`vectorized_map_reduce_all` is not bit-identical and reaches 0.57x (AVX512, 127 floats);
llama.cpp style per-vector horizontal reduce into double is 0.70-0.86x everywhere.

### GitHub-hosted runners (workflow run 46605795556, 2026-12-01)

Shared VMs: timings are noisy (use for the trend). All finished jobs: bit-exactness check
`3720 rows checked, 0 mismatches` for every ISA. Speedup of the fused kernel vs master
(range over the hot `h` / cold `c` variants of each size):

| Runner | CPU / ISA | 4096 | 32000 | 151936 | 127 |
|---|---|---|---|---|---|
| ubuntu-22.04 | AMD EPYC 7763, AVX2 | 1.12-1.14x | 1.14-1.17x | 1.13-1.16x | 0.96-0.97x |
| ubuntu-24.04 | Intel Xeon 6975P-C, AVX2 | 1.08-1.13x | 1.07-1.12x | 1.08-1.11x | 1.02-1.03x |
| ubuntu-24.04 | Intel Xeon 6975P-C, AVX512 | 1.07-1.08x | 1.08-1.12x | 1.06-1.08x | 0.96-0.98x |
| ubuntu-22.04-arm | aarch64, NEON | 1.04-1.05x | 1.04-1.05x | 1.04-1.05x | 1.02x |
| ubuntu-24.04-arm | aarch64, NEON | 1.02-1.03x | 1.06x | 1.06-1.07x | 1.00x |
| macos-15-intel | Core i7-8700B, AVX2 | 0.98-0.99x | 0.98-1.07x | 0.98-1.04x | 0.91-1.06x |
| macos-15 | Apple Silicon, NEON | not run yet (queued) | | | |

Conclusions: the fused kernel is never meaningfully slower; gains grow with row size (+2-17% for
rows >= 4096, largest on server x86, smallest on NEON), neutral for short rows. macos-15-intel
(old 8th-gen Core) is a tie within noise. Rejected variants again: the llama.cpp style is slower on
every runner (0.77-0.87x on x86, 0.88-0.99x on NEON); the scalar-exp-tail variant is not
bit-identical and drops to 0.56-0.69x for short rows with AVX512.

### `benchmark_ops` (inline version, Ryzen AI MAX+ 395, 1 thread pinned, median of 5 alternating runs)

`OMP_NUM_THREADS=1 taskset -c N benchmark_ops softmax|masked_softmax|softmax_sizes cpu`, master vs branch
built from the same benchmark source. `softmax` (100x512) is too small to show a difference.

| case | master ms | branch | speedup |
|---|---|---|---|
| softmax 100x512 | 0.0215 | 0.0214 | 1.00x |
| masked_softmax | 0.2639 | 0.2442 | 1.08x |
| 33026x127 | 2.312 | 2.223 | 1.04x |
| 8192x512 | 1.812 | 1.785 | 1.02x |
| 1024x4096 | 2.091 | 1.962 | 1.07x |
| 131x32000 | 1.950 | 1.793 | 1.09x |
| 27x151936 | 1.916 | 1.769 | 1.08x |

End to end (gate harness, whisper medium and large-v3, 2 threads, 5 clips, master vs branch wheels):
identical transcripts/WER and throughput within +-0.6% (softmax is a small share of whisper).

## CI

`.github/workflows/softmax-benchmark.yml` runs `run.sh` on ubuntu-22.04/24.04 (x86), ubuntu-22.04-arm/24.04-arm
and macos-15 (arm64, NEON) and macos-15-intel. Trigger it from the Actions tab (workflow_dispatch) or by a PR touching the
kernels. The job fails on any bit-exactness mismatch; the benchmark table is in each job's summary and in the
`softmax-<os>` artifact. Hosted runners are shared VMs, so timings are noisy and the CPU model varies between runs
(the job prints it): compare trends across hardware, confirm small deltas locally.
