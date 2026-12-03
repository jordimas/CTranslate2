#!/usr/bin/env bash
# Measures the impact of the softmax change: builds a baseline (same sources, but src/cpu/kernels.cc
# from BASE_REF) and a candidate (the checked-out tree), then
#   runs benchmark_ops (softmax, masked_softmax, softmax_sizes) alternating baseline/candidate.
# Run from the repository root. Linux (x86_64/aarch64) and macOS. Results go to $OUT/summary.md.
#
# Env: BASE_REF   git ref providing the baseline kernels.cc (default: origin/master merge-base)
#      OUT        output dir (default: ./softmax-impact)
#      BENCH_REPS alternating repetitions per benchmark (default 5)
#      CMAKE_EXTRA  extra cmake options (overrides the per-platform backend selection)
#      SKIP_DEPS  1 to skip installing system packages
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
OUT=${OUT:-$ROOT/softmax-impact}
BASE_REF=${BASE_REF:-$(git merge-base HEAD origin/master)}
BENCH_REPS=${BENCH_REPS:-5}
MKL_VERSION=${MKL_VERSION:-2025.3}
OS=$(uname -s); ARCH=$(uname -m)
JOBS=$( (nproc || sysctl -n hw.logicalcpu) 2>/dev/null )
mkdir -p "$OUT"
SUMMARY=$OUT/summary.md
log() { echo "[softmax-impact] $*" >&2; }

# ---- backend selection (same backends as the CI jobs / wheels of each platform) ----
CMAKE_BACKEND=()
if [ -n "${CMAKE_EXTRA:-}" ]; then
  read -r -a CMAKE_BACKEND <<<"$CMAKE_EXTRA"
elif [ "$OS" = Darwin ]; then
  CMAKE_BACKEND=(-DCMAKE_OSX_ARCHITECTURES="$ARCH" -DWITH_ACCELERATE=ON -DWITH_MKL=OFF
                 -DOPENMP_RUNTIME=NONE -DWITH_RUY=ON -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON)
elif [ "$ARCH" = aarch64 ]; then
  [ "${SKIP_DEPS:-0}" = 1 ] || { sudo -n apt-get update -qq && sudo -n apt-get install -y -qq libopenblas-dev; }
  CMAKE_BACKEND=(-DWITH_MKL=OFF -DWITH_OPENBLAS=ON -DWITH_RUY=ON -DOPENMP_RUNTIME=COMP)
elif [ -d /opt/intel/oneapi/mkl ] || sudo -n true 2>/dev/null; then
  [ "${SKIP_DEPS:-0}" = 1 ] || [ -d /opt/intel/oneapi/mkl ] || python/tools/install_mkl.sh "$MKL_VERSION"
  CMAKE_BACKEND=(-DWITH_MKL=ON -DOPENMP_RUNTIME=INTEL)
elif [ -d "$HOME/sc/CTranslate2/.build-deps/include" ]; then
  CMAKE_BACKEND=(-DWITH_MKL=ON -DMKL_ROOT="$HOME/sc/CTranslate2/.build-deps" -DOPENMP_RUNTIME=COMP)
else
  CMAKE_BACKEND=(-DWITH_MKL=OFF -DWITH_OPENBLAS=ON -DOPENMP_RUNTIME=COMP)
fi

# ---- sources: candidate = this tree, baseline = same tree with the BASE_REF kernels.cc ----
CAND=$ROOT
BASE=$OUT/src-baseline
rm -rf "$BASE"; mkdir -p "$BASE"
tar -C "$ROOT" --exclude=./.git --exclude=./softmax-impact --exclude='./build*' --exclude=./install -cf - . | tar -C "$BASE" -xf -
git show "$BASE_REF:src/cpu/kernels.cc" > "$BASE/src/cpu/kernels.cc"
git show "$BASE_REF:third_party/neon_mathfun.h" > "$BASE/third_party/neon_mathfun.h"
if cmp -s "$BASE/src/cpu/kernels.cc" "$CAND/src/cpu/kernels.cc"; then
  log "baseline and candidate kernels.cc are identical (BASE_REF=$BASE_REF)"; fi

build() { # name srcdir
  log "building $1"
  cmake -S "$2" -B "$OUT/build-$1" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_INSTALL_PREFIX="$OUT/prefix-$1" -DBUILD_TESTS=ON -DBUILD_CLI=OFF \
        -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
        "${CMAKE_BACKEND[@]}" >"$OUT/cmake-$1.log" 2>&1 || { tail -30 "$OUT/cmake-$1.log"; exit 1; }
  cmake --build "$OUT/build-$1" --parallel "$JOBS" --target install >"$OUT/build-$1.log" 2>&1 \
    || { tail -40 "$OUT/build-$1.log"; exit 1; }
}
build baseline "$BASE"
build candidate "$CAND"

# ---- benchmark_ops ----
log "benchmark_ops"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 - "$OUT" "$BENCH_REPS" "$BASE_REF" >"$OUT/bench.md" <<'PY'
import os, re, statistics, subprocess, sys
out, reps, base_ref = sys.argv[1], int(sys.argv[2]), sys.argv[3]
bins = {n: f"{out}/build-{n}/tests/benchmark_ops" for n in ("baseline", "candidate")}
pin = ["taskset", "-c", "1"] if subprocess.call(["which", "taskset"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0 and (os.cpu_count() or 1) > 1 else []
res = {}
labels = []
for rep in range(reps):
    order = list(bins) if rep % 2 == 0 else list(reversed(list(bins)))
    for op in ("softmax", "masked_softmax", "softmax_sizes"):
        for name in order:
            err = subprocess.run(pin + [bins[name], op, "cpu"], capture_output=True, text=True).stderr
            avgs = [float(x) for x in re.findall(r"avg\s+([\d.]+) ms", err)]
            ls = re.findall(r"softmax \d+x\d+", err) if op == "softmax_sizes" else [op]
            for l, a in zip(ls, avgs):
                res.setdefault((l, name), []).append(a)
                if l not in labels: labels.append(l)
print(f"| case | baseline ms | candidate ms | speedup |\n|---|---|---|---|")
for l in labels:
    b = statistics.median(res[(l, "baseline")]); c = statistics.median(res[(l, "candidate")])
    print(f"| {l} | {b:.4f} | {c:.4f} | {b/c:.2f}x |")
PY
{
  echo "### softmax impact on $(uname -s) $ARCH"
  echo "CPU: $( (grep -m1 -E 'model name|Model' /proc/cpuinfo | cut -d: -f2) 2>/dev/null || sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
  echo "Baseline kernels.cc from \`${BASE_REF:0:9}\`, 1 thread, median of $BENCH_REPS alternating runs of \`benchmark_ops\`."
  echo; cat "$OUT/bench.md"
} >"$SUMMARY"
cat "$SUMMARY"

# ---- ARM / NEON Instability & Contributor Analysis ----
if [ "$ARCH" = aarch64 ] || [ "$ARCH" = arm64 ]; then
  python3 "$ROOT/tools/benchmark/softmax_impact/arm_instability.py"
fi
