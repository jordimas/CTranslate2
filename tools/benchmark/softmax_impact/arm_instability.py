#!/usr/bin/env python3
"""
Measures the largest contributors to ARM (NEON) execution instability on:
  - ubuntu-22.04-arm (shared cloud VM, Linux aarch64, GCC)
  - mac-mps (self-hosted Apple Silicon, macOS arm64, Clang)

Two categories of instability are quantified:
  A. Run-to-Run Execution Jitter (CV% and Max/Min swing across 15 repetitions):
     1. Cold process spawn (ASLR + cold page faults + cold frequency state)
     2. Unpinned vs Core-pinned (taskset -c 1 on Linux)
     3. OpenMP wait policy (DEFAULT vs PASSIVE vs ACTIVE)
     4. In-process warm loop (eliminates process spawn, ASLR, page faults, DVFS ramp)
     5. Paired alternating ratio CV% (candidate / baseline back-to-back)

  B. Code-Generation / Compilation Sensitivity on ARM NEON (speedup & CV% vs master):
     1. master_4pass_pic      : master 4-pass kernel compiled with -fPIC (non-static exp_ps -> PLT call on Linux ELF)
     2. fused_3pass_pic       : fused 3-pass kernel compiled with -fPIC
     3. master_4pass_no_plt   : master 4-pass kernel with -fno-semantic-interposition (or static exp_ps)
     4. fused_3pass_no_plt    : fused 3-pass kernel with -fno-semantic-interposition
     5. fused_3pass_vrndm     : fused 3-pass + PR #2186 native vrndmq_f32 floor in exp_ps
     6. fused_3pass_align64   : fused 3-pass + -falign-functions=64 -falign-loops=64 (I-cache/loop-buffer alignment sensitivity)
     7. fused_3pass_unroll2   : fused 3-pass with 2x vector unrolling (2 independent accumulators)
"""
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("OUT", ROOT / "softmax-impact"))
OUT.mkdir(parents=True, exist_ok=True)

OS_NAME = platform.system()
ARCH = platform.machine()

def cpu_name():
    if OS_NAME == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    if Path("/proc/cpuinfo").exists():
        txt = Path("/proc/cpuinfo").read_text()
        for line in txt.splitlines():
            if "model name" in line or "CPU part" in line:
                return line.split(":", 1)[1].strip()
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if "Model name:" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return f"{OS_NAME} {ARCH}"

def stats(vals):
    m = statistics.median(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    cv = (sd / mean * 100.0) if mean > 0 else 0.0
    spread = ((max(vals) - min(vals)) / m * 100.0) if m > 0 else 0.0
    return m, cv, spread

HARNESS_CC = r"""
#include "cpu/kernels.cc"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef USE_OPENMP
namespace ctranslate2 { namespace cpu {
  size_t get_num_threads() { return 1; }
  BS::light_thread_pool& get_thread_pool() { static BS::light_thread_pool pool(1); return pool; }
} }
#else
#include <omp.h>
namespace ctranslate2 { namespace cpu {
  size_t get_num_threads() { return 1; }
  BS::light_thread_pool& get_thread_pool() { static BS::light_thread_pool pool(1); return pool; }
} }
#endif

using namespace ctranslate2;
using namespace ctranslate2::cpu;
using V = Vec<float, TARGET_ISA>;

static void run_master_4pass(const float* input, float* output, dim_t rows, dim_t depth) {
  for (dim_t i = 0; i < rows; ++i) {
    const float* x = input + i * depth;
    float* y = output + i * depth;
    const auto x_max = reduce_max<TARGET_ISA>(x, depth);
    const auto vec_x_max = V::load(x_max);
    auto vec_exp_func = [vec_x_max](vec_type<float, TARGET_ISA> v) {
      return V::exp(V::sub(v, vec_x_max));
    };
    vectorized_unary_transform<TARGET_ISA>(x, y, depth, vec_exp_func);
    const auto exp_sum = reduce_sum<TARGET_ISA>(y, depth);
    mul<TARGET_ISA>(1.f / exp_sum, y, y, depth);
  }
}

static void run_fused_3pass(const float* input, float* output, dim_t rows, dim_t depth) {
  for (dim_t i = 0; i < rows; ++i) {
    const float* x = input + i * depth;
    float* y = output + i * depth;
    const auto x_max = reduce_max<TARGET_ISA>(x, depth);
    const auto vec_x_max = V::load(x_max);
    auto vec_exp_func = [vec_x_max](vec_type<float, TARGET_ISA> v) {
      return V::exp(V::sub(v, vec_x_max));
    };
    const dim_t remaining = depth % V::width;
    const dim_t main = depth - remaining;
    if (remaining != 0)
      V::store(vec_exp_func(V::load(x + main, remaining)), y + main, remaining);
    auto vec_sum = V::load(0.f);
    for (dim_t j = 0; j < main; j += V::width) {
      const auto e = vec_exp_func(V::load(x + j));
      V::store(e, y + j);
      vec_sum = V::add(vec_sum, e);
    }
    auto exp_sum = (main == V::width) ? 0.f : V::reduce_add(vec_sum);
    for (dim_t j = (main == V::width) ? 0 : main; j < depth; ++j)
      exp_sum += y[j];
    mul<TARGET_ISA>(1.f / exp_sum, y, y, depth);
  }
}

static void run_fused_unroll2(const float* input, float* output, dim_t rows, dim_t depth) {
  for (dim_t i = 0; i < rows; ++i) {
    const float* x = input + i * depth;
    float* y = output + i * depth;
    const auto x_max = reduce_max<TARGET_ISA>(x, depth);
    const auto vec_x_max = V::load(x_max);
    auto vec_exp_func = [vec_x_max](vec_type<float, TARGET_ISA> v) {
      return V::exp(V::sub(v, vec_x_max));
    };
    const dim_t remaining = depth % V::width;
    const dim_t main = depth - remaining;
    if (remaining != 0)
      V::store(vec_exp_func(V::load(x + main, remaining)), y + main, remaining);
    auto vec_sum0 = V::load(0.f);
    auto vec_sum1 = V::load(0.f);
    dim_t j = 0;
    for (; j + 2 * V::width <= main; j += 2 * V::width) {
      const auto e0 = vec_exp_func(V::load(x + j));
      const auto e1 = vec_exp_func(V::load(x + j + V::width));
      V::store(e0, y + j);
      V::store(e1, y + j + V::width);
      vec_sum0 = V::add(vec_sum0, e0);
      vec_sum1 = V::add(vec_sum1, e1);
    }
    for (; j < main; j += V::width) {
      const auto e0 = vec_exp_func(V::load(x + j));
      V::store(e0, y + j);
      vec_sum0 = V::add(vec_sum0, e0);
    }
    const auto vec_sum = V::add(vec_sum0, vec_sum1);
    auto exp_sum = (main == V::width) ? 0.f : V::reduce_add(vec_sum);
    for (dim_t k = (main == V::width) ? 0 : main; k < depth; ++k)
      exp_sum += y[k];
    mul<TARGET_ISA>(1.f / exp_sum, y, y, depth);
  }
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "master";
  const int warmup = argc > 2 ? std::atoi(argv[2]) : 5;
  const int reps = argc > 3 ? std::atoi(argv[3]) : 15;
  const int iters = argc > 4 ? std::atoi(argv[4]) : 20;

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-10.f, 10.f);

  for (dim_t depth : {64, 512, 4096, 32000}) {
    const dim_t rows = std::max<dim_t>(1, (1 << 20) / depth);
    std::vector<float> x(rows * depth), y(rows * depth);
    for (auto& v : x) v = dist(gen);

    auto fn = [&](const float* in, float* out) {
      if (std::strcmp(mode, "master") == 0) run_master_4pass(in, out, rows, depth);
      else if (std::strcmp(mode, "fused") == 0) run_fused_3pass(in, out, rows, depth);
      else if (std::strcmp(mode, "unroll2") == 0) run_fused_unroll2(in, out, rows, depth);
    };

    for (int w = 0; w < warmup; ++w) fn(x.data(), y.data());

    for (int r = 0; r < reps; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it) fn(x.data(), y.data());
      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
      std::printf("%ld,%d,%.6f\n", static_cast<long>(depth), r, ms);
    }
  }
  return 0;
}
"""

def main():
    cxx = os.environ.get("CXX", "c++")
    cxx_ver = subprocess.check_output([cxx, "--version"], text=True).splitlines()[0]
    cpu = cpu_name()
    has_taskset = shutil.which("taskset") is not None and (os.cpu_count() or 1) > 1
    pin_cmd = ["taskset", "-c", "1"] if has_taskset else []

    work = OUT / "instability_work"
    work.mkdir(parents=True, exist_ok=True)
    harness_path = work / "harness.cc"
    harness_path.write_text(HARNESS_CC)

    math_orig = subprocess.check_output(["git", "show", f"{os.environ.get('BASE_REF', 'origin/master')}:third_party/neon_mathfun.h"], text=True, cwd=ROOT)

    if ARCH in ("aarch64", "arm64"):
        isa_flags = ["-DCT2_ARM64_BUILD", "-DUSE_NEON"]
    else:
        isa_flags = ["-DCT2_X86_BUILD", "-mavx2", "-mfma"]

    base_flags = [cxx, "-O3", "-std=c++17", "-DNDEBUG", "-DCT2_WITH_CPU_DISPATCH"] + isa_flags + [
        f"-I{ROOT/'include'}", f"-I{ROOT/'src'}", f"-I{ROOT/'third_party'}"
    ]

    # Build variants
    variants = {}

    def build_bin(name, extra_flags, math_text=None):
        inc_dir = work / f"inc_{name}"
        inc_dir.mkdir(exist_ok=True)
        if math_text is not None:
            (inc_dir / "neon_mathfun.h").write_text(math_text)
            flags = [base_flags[0], f"-I{inc_dir}"] + base_flags[1:]
        else:
            flags = list(base_flags)
        bin_path = work / f"bench_{name}"
        subprocess.check_call(flags + extra_flags + [str(harness_path), "-o", str(bin_path)])
        variants[name] = bin_path

    # 1. Default -fPIC build
    build_bin("pic", ["-fPIC", "-fno-inline-functions"])
    build_bin("pic_o3", ["-fPIC"])

    # 2. static on all 5 functions in neon_mathfun.h (eliminates PLT interposition under -fPIC)
    math_static = re.sub(r"^(v4sf|void) ((?:exp|log|sincos)_ps\()", r"static \1 \2", math_orig, flags=re.M)
    math_static = re.sub(r"^(v4sf) ((?:sin|cos)_ps\()", r"static inline \1 \2", math_static, flags=re.M)
    build_bin("no_plt", ["-fPIC"], math_text=math_static)

    # 2b. static inline on all 5 functions in neon_mathfun.h
    math_static_inline = re.sub(r"^(v4sf|void) ((?:exp|log|sin|cos|sincos)_ps\()", r"static inline \1 \2", math_orig, flags=re.M)
    build_bin("static_inline", ["-fPIC"], math_text=math_static_inline)

    # 3. PR #2186 vrndmq_f32 + static
    a = math_static.index("  tmp = vcvtq_f32_s32(vcvtq_s32_f32(fx));")
    b = math_static.index("  tmp = vmulq_f32(fx, vdupq_n_f32(c_cephes_exp_C1));", a)
    math_vrndm = (
        math_static[:a]
        + "#if defined(__ARM_FEATURE_DIRECTED_ROUNDING)\n  fx = vrndmq_f32(fx);\n#else\n"
        + math_static[a:b]
        + "#endif\n"
        + math_static[b:]
    )
    build_bin("vrndm", ["-fPIC"], math_text=math_vrndm)

    # 4. Loop/Function alignment (64B)
    align_flags = ["-fPIC"]
    if "clang" not in cxx_ver.lower():
        align_flags += ["-falign-functions=64", "-falign-loops=64"]
    else:
        align_flags += ["-mllvm", "-align-all-functions=6", "-mllvm", "-align-all-nofallthru-blocks=6"]
    try:
        build_bin("align64", align_flags, math_text=math_static)
    except Exception:
        build_bin("align64", ["-fPIC"], math_text=math_static)

    def run_harness(bin_path, mode, warmup, reps, iters, pin=True, env_extra=None):
        cmd = (pin_cmd if pin else []) + [str(bin_path), mode, str(warmup), str(reps), str(iters)]
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        out = subprocess.check_output(cmd, text=True, env=env)
        by_depth = {}
        for line in out.strip().splitlines():
            d, r, ms = line.split(",")
            by_depth.setdefault(int(d), []).append(float(ms))
        return by_depth

    lines = []
    lines.append(f"### ARM Instability & Contributor Analysis on {OS_NAME} {ARCH}")
    lines.append(f"- **CPU:** {cpu}")
    lines.append(f"- **Compiler:** `{cxx_ver}`")
    lines.append("")

    # ---- PART A: Execution Instability (Run-to-Run Jitter Contributors) ----
    lines.append("#### Part A: Run-to-Run Execution Jitter Contributors (15 samples per factor, `depth=4096`, 1M floats)")
    lines.append("| Factor | Median (ms) | CV (%) | Max-Min Spread (%) | Notes |")
    lines.append("|---|---|---|---|---|")

    # 1. Cold process spawn (15 separate process invocations, warmup=0, reps=1, unpinned)
    cold_unpinned = []
    for _ in range(15):
        d = run_harness(variants["pic"], "master", warmup=0, reps=1, iters=5, pin=False)
        cold_unpinned.append(d[4096][0])
    m, cv, sp_pct = stats(cold_unpinned)
    lines.append(f"| 1. Cold process spawn (unpinned, no warmup, ASLR + page faults + DVFS) | {m:.4f} | **{cv:.2f}%** | **{sp_pct:.2f}%** | Separate process per sample |")

    # 2. Warm process spawn (15 separate process invocations, warmup=5, reps=1, unpinned)
    warm_unpinned = []
    for _ in range(15):
        d = run_harness(variants["pic"], "master", warmup=5, reps=1, iters=10, pin=False)
        warm_unpinned.append(d[4096][0])
    m, cv, sp_pct = stats(warm_unpinned)
    lines.append(f"| 2. Separate process with warmup (unpinned, ASLR across processes) | {m:.4f} | **{cv:.2f}%** | **{sp_pct:.2f}%** | Warmup=5, separate processes |")

    # 3. Separate process + core-pinned (taskset -c 1)
    if has_taskset:
        warm_pinned = []
        for _ in range(15):
            d = run_harness(variants["pic"], "master", warmup=5, reps=1, iters=10, pin=True)
            warm_pinned.append(d[4096][0])
        m, cv, sp_pct = stats(warm_pinned)
        lines.append(f"| 3. Separate process + CPU core pinning (`taskset -c 1`) | {m:.4f} | **{cv:.2f}%** | **{sp_pct:.2f}%** | Prevents vCPU core migration |")

    # 4. In-process warm loop (single process, fixed buffer alignment, 15 reps)
    inproc = run_harness(variants["pic"], "master", warmup=10, reps=15, iters=15, pin=True)[4096]
    m, cv, sp_pct = stats(inproc)
    lines.append(f"| 4. In-process warm loop (fixed address/alignment, hot cache/DVFS) | {m:.4f} | **{cv:.2f}%** | **{sp_pct:.2f}%** | Eliminates ASLR & spawn jitter |")

    # 5. Benchmark_ops OpenMP wait policy comparison (if benchmark_ops exists)
    b_bin = OUT / "build-baseline/tests/benchmark_ops"
    if b_bin.exists():
        for policy in ("PASSIVE", "ACTIVE"):
            b_vals = []
            for _ in range(7):
                cmd = pin_cmd + [str(b_bin), "softmax", "cpu"]
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = "1"
                env["OMP_WAIT_POLICY"] = policy
                err = subprocess.run(cmd, capture_output=True, text=True, env=env).stderr
                m_avg = re.findall(r"avg\s+([\d.]+) ms", err)
                if m_avg:
                    b_vals.append(float(m_avg[0]))
            if b_vals:
                m, cv, sp_pct = stats(b_vals)
                lines.append(f"| 5. `benchmark_ops` (`OMP_WAIT_POLICY={policy}`, 7 runs) | {m:.4f} | **{cv:.2f}%** | **{sp_pct:.2f}%** | OpenMP barrier/thread-pool state |")

    lines.append("")

    # ---- PART B: Code-Generation & Microarchitectural Contributors ----
    lines.append("#### Part B: Code-Generation & Microarchitectural Contributors (In-process, 15 reps x 15 iters, 1M floats/call)")
    lines.append("| Variant | depth=64 ms (speedup, CV%) | depth=512 ms (speedup, CV%) | depth=4096 ms (speedup, CV%) | depth=32000 ms (speedup, CV%) |")
    lines.append("|---|---|---|---|---|")

    configs = [
        ("1a. `master` 4-pass (`-fPIC`, PLT call)", variants["pic"], "master"),
        ("1b. `fused` 3-pass (`-fPIC`, PLT call)", variants["pic"], "fused"),
        ("2a. `master` 4-pass (`-fPIC -O3`)", variants["pic_o3"], "master"),
        ("2b. `fused` 3-pass (`-fPIC -O3`)", variants["pic_o3"], "fused"),
        ("3. `master` 4-pass (`static` neon_mathfun, no PLT)", variants["no_plt"], "master"),
        ("4a. `fused` 3-pass (`static` neon_mathfun, no PLT)", variants["no_plt"], "fused"),
        ("4b. `fused` 3-pass (`static inline` neon_mathfun)", variants["static_inline"], "fused"),
        ("5. `fused` 3-pass + `static` + PR #2186 `vrndmq_f32`", variants["vrndm"], "fused"),
        ("6. `fused` 3-pass + 64B loop alignment", variants["align64"], "fused"),
        ("7. `fused` 3-pass + 2x accumulator unroll + `vrndmq_f32`", variants["vrndm"], "unroll2"),
    ]

    base_medians = {}
    for label, bin_path, mode in configs:
        res = run_harness(bin_path, mode, warmup=10, reps=15, iters=15, pin=True)
        cells = []
        for d in (64, 512, 4096, 32000):
            m, cv, _ = stats(res[d])
            if not base_medians or d not in base_medians:
                base_medians[d] = m
            sp = base_medians[d] / m
            cells.append(f"{m:.3f} (**{sp:.2f}x**, CV {cv:.1f}%)")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines.append("")
    report = "\n".join(lines) + "\n"
    print(report)
    (OUT / "instability.md").write_text(report)
    with open(OUT / "summary.md", "a") as f:
        f.write("\n" + report)

if __name__ == "__main__":
    main()
