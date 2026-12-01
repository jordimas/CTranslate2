#!/usr/bin/env bash
# Standalone softmax exp+sum fusion check/benchmark. Builds one binary per kernel ISA this CPU
# supports (x86: AVX2, AVX512; arm64: NEON), verifies bit-exactness against the 4-pass kernel,
# then benchmarks single-threaded. Works on Linux and macOS (g++ or clang++).
# Usage: tools/benchmark/softmax_exp_sum/run.sh [core-to-pin (Linux only, default 2)]
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${OUT:-$(mktemp -d)}
CORE=${1:-2}
CXX=${CXX:-c++}
ARCH=$(uname -m)
SRC="$ROOT/tools/benchmark/softmax_exp_sum/bench.cc"

pin() { if command -v taskset >/dev/null 2>&1; then taskset -c "$CORE" "$@"; else "$@"; fi; }
build() { # name, arch-defines-and-flags
  $CXX -O3 -std=c++17 -DCT2_WITH_CPU_DISPATCH $2 \
    -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/third_party" "$SRC" -o "$OUT/bench_$1"
}
cpu_model() {
  if [ -r /proc/cpuinfo ]; then grep -m1 -E 'model name|Model' /proc/cpuinfo | cut -d: -f2 | xargs
  elif command -v sysctl >/dev/null; then sysctl -n machdep.cpu.brand_string 2>/dev/null || sysctl -n hw.model
  else echo unknown; fi
}
echo "CPU: $(cpu_model) ($ARCH), compiler: $($CXX --version | head -1)"

isas=()
case "$ARCH" in
  x86_64|amd64)
    if [ -r /proc/cpuinfo ]; then flags=$(grep -m1 '^flags' /proc/cpuinfo)
    else flags=$(sysctl -n machdep.cpu.features machdep.cpu.leaf7_features 2>/dev/null | tr 'A-Z' 'a-z' || true); fi
    has() { for f in "$@"; do grep -qwi -- "$f" <<<"$flags" || return 1; done; }
    if has avx2 fma; then build avx2 "-DCT2_X86_BUILD -mavx2 -mfma"; isas+=(avx2); fi
    if has avx512f avx512dq avx512vl avx512bw avx512cd; then
      build avx512 "-DCT2_X86_BUILD -mavx512f -mavx512cd -mavx512vl -mavx512bw -mavx512dq"; isas+=(avx512); fi ;;
  aarch64|arm64)
    build neon "-DCT2_ARM64_BUILD -DUSE_NEON"; isas+=(neon) ;;
  *) echo "unsupported architecture: $ARCH" >&2; exit 1 ;;
esac
[ ${#isas[@]} -gt 0 ] || { echo "no supported SIMD ISA found" >&2; exit 1; }

for isa in "${isas[@]}"; do
  echo "=== $isa"
  pin "$OUT/bench_$isa" verify
  pin "$OUT/bench_$isa"
done
