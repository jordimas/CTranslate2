# CPU softmax: fuse exp and sum (4 passes -> 3)

`cpu::softmax` (non-log) used to run `max`, `exp -> y`, `sum(y)`, `y *= 1/sum`. The `exp` and `sum`
passes are now one loop (`vectorized_transform_and_sum` in `src/cpu/kernels.cc`). The result is
**bit-identical**: same lane-wise accumulators, same horizontal reduction, and the remainder is
computed with the vector exp (partial load/store) then added as scalars, exactly as before.
Rows of at most one vector (and the width-1 generic kernel) keep the old two-step sequence.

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
2. **Bit-exactness vs the 4-pass kernel**: `tools/benchmark/softmax_exp_sum/run.sh` builds per-ISA
   binaries, runs `verify` (sizes 1..300 and large, 4 scales, -inf rows, memcmp == 0) then the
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
