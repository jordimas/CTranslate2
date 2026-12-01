#!/usr/bin/env bash
# Standalone softmax exp+sum fusion check/benchmark. Builds one binary per ISA this CPU
# supports, verifies bit-exactness against the 4-pass kernel, then benchmarks (1 thread).
# Usage: tools/benchmark/softmax_exp_sum/run.sh [core-to-pin]   (default core 2)
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${OUT:-$(mktemp -d)}
CORE=${1:-2}
CXX=${CXX:-g++}
flags=$(grep -m1 '^flags\|^Features' /proc/cpuinfo || true)
build() { # name, flags
  $CXX -O3 -std=c++17 -fopenmp -DCT2_WITH_CPU_DISPATCH -DCT2_X86_BUILD $2 \
    -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/third_party" \
    "$ROOT/tools/benchmark/softmax_exp_sum/bench.cc" -o "$OUT/bench_$1"
}
echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
isas=()
if grep -qw avx2 <<<"$flags" && grep -qw fma <<<"$flags"; then build avx2 "-mavx2 -mfma"; isas+=(avx2); fi
if grep -qw avx512f <<<"$flags" && grep -qw avx512dq <<<"$flags" && grep -qw avx512vl <<<"$flags" \
   && grep -qw avx512bw <<<"$flags" && grep -qw avx512cd <<<"$flags"; then
  build avx512 "-mavx512f -mavx512cd -mavx512vl -mavx512bw -mavx512dq"; isas+=(avx512); fi
for isa in "${isas[@]}"; do
  echo "=== $isa"
  OMP_NUM_THREADS=1 taskset -c "$CORE" "$OUT/bench_$isa" verify
  OMP_NUM_THREADS=1 taskset -c "$CORE" "$OUT/bench_$isa"
done
