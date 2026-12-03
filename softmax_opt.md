# CPU Softmax Optimization (`softmax_fuse_exp_sum`) — Conversation & Investigation Log

Date: 2026-12-01 / 2026-12-02  
Branch: `softmax_fuse_exp_sum` (PR #21 on `jordimas/CTranslate2`) and `softmax_fuse_minimal`

---

## 1. Goal

> Add to `/home/jordi/sc/CTranslate2.fixes/softmax.md` the goal of producing a numerically accurate output identical to `master` and that has better latency or the same across all hardware. Absolutely no regression in latency.

Added to `/home/jordi/sc/CTranslate2.fixes/softmax.md`:

```markdown
## Goal

Produce a numerically accurate output identical to `master` with better or equal latency across all hardware. Absolutely no regression in latency is acceptable.
```

---

## 2. Initial Analysis of `softmax.md` Results

Based on the strict goal (**identical numerical output to `master`** and **zero latency regression across all hardware**), the initial implementation in `softmax_fuse_exp_sum` had three issues to address:

1. **ARM (NEON) Latency Regression (0.95x–0.99x on Linux ARM):**
   - On both `ubuntu-22.04-arm` and `ubuntu-24.04-arm`, unmasked softmax was **1–5% slower** across almost every shape.
   - `macos-15` (Apple Silicon) was still pending in run `46623229806`.

2. **1-Vector Row Numerical Divergence (~1 ULP difference):**
   - The notes stated: *"Output is bit-identical to the old kernel, except for rows of exactly one vector (8 floats AVX2, 16 AVX512), where the old code summed the lanes sequentially and the normalization sum can differ by ~1 ulp."*
   - **Root cause:** In `master`'s `reduce_sum` (`vectorized_map_reduce_all`), when `size <= VecType::width`, the vector reduction is skipped (`if (count > 1)`) and elements are summed sequentially as scalars (`y[0] + y[1] + ...`), whereas the fused loop reduced the single vector horizontally via `VecType::reduce_add(vec_sum)`.
   - **Fix:** When `size == VecType::width`, sum `y[0..size-1]` sequentially after the loop instead of calling `VecType::reduce_add(vec_sum)`.

3. **Short-Row Latency (`65536x64` showing `0.97x` on Xeon 6975P-C and `0.96x` on Apple M1):**
   - Needed to check whether a short-row threshold (`size <= 64` or `size <= 128`) improved short rows or if the `0.96x–0.97x` readings were shared-runner CI jitter.

---

## 3. Pulling the `macos-15` (Apple M1) Results from Initial Run `46623229806`

Inspecting the logs of job `142614912391` (`macos-15`) in run `46623229806` showed that `benchmark_ops` had completed before the release-gate step hit the 150-minute timeout:

- **Apple M1 (`macos-15`):**
  - `softmax` (100x512): **1.13x**
  - `masked_softmax`: **1.03x**
  - `softmax 65536x64`: 0.96x
  - `softmax 33026x127`: 0.97x
  - `softmax 8192x512`: **1.06x**
  - `softmax 4194x1000`: **1.09x**
  - `softmax 1024x4096`: **1.15x**
  - `softmax 131x32000`: **1.15x**
  - `softmax 27x151936`: **1.14x**

This showed that Apple Silicon (`NEON` with Clang) gained **+6% to +15%** on rows $\ge 512$, while Linux ARM (`NEON` with GCC on Neoverse) regressed by **1% to 5%** on unmasked shapes.

---

## 4. Exact Bit-Identity Fix (`size == VecType::width`) & Verification

By placing the 1-vector sequential sum check **after** the main loop:

```cpp
const dim_t remaining = size % VecType::width;
const dim_t main = size - remaining;
if (remaining != 0)  // Stored first to not read it back right after a partial store.
  VecType::store(vec_exp_func(VecType::load(x + main, remaining)), y + main, remaining);
auto vec_sum = VecType::load(0.f);
for (dim_t j = 0; j < main; j += VecType::width) {
  const auto e = vec_exp_func(VecType::load(x + j));
  VecType::store(e, y + j);
  vec_sum = VecType::add(vec_sum, e);
}
float exp_sum;
if (size == VecType::width) {
  exp_sum = 0.f;
  for (dim_t j = 0; j < size; ++j)
    exp_sum += y[j];
} else {
  exp_sum = VecType::reduce_add(vec_sum);
  for (dim_t j = main; j < size; ++j)
    exp_sum += y[j];
}
```

- We removed the `size == W` tolerance exception in `tools/benchmark/softmax_exp_sum/bench.cc` so every row size is checked with strict `std::memcmp(a.data(), b.data(), size * sizeof(float)) == 0`.
- Result across all platforms and ISAs (`AVX2`, `AVX512`, `NEON`):
  - **`verify: 3720 rows checked, 0 mismatches`** (100% bit-identical to `master` across all sizes).
  - All 10 GoogleTest `SoftMax` tests in `tests/ops_test.cc` pass under `CT2_FORCE_CPU_ISA` = default, `GENERIC`, `AVX`, `AVX2`, `AVX512`.

---

## 5. CI Experiments on PR #21

### Experiment A: Two-path runtime branch (`if (size <= 128) { 4-pass } else { fused }`) — Commit `55ef8f437` / `63402dfbc` / `b50a2cf85` / `9488fe7d4`
We tested keeping both the 4-pass path (for short rows `size <= 128` or `size <= 64`) and the 3-pass fused path inside `cpu::softmax`'s `parallel_for` lambda across CI runs `46696864765`, `46819771729`, `46839882801`, and `46842752005`:

- **Finding 1 (Code bloat / register pressure in `parallel_for` lambda):** Having both `vectorized_unary_transform + reduce_sum` and the inline fused loop in the same compiled lambda increased code size and register pressure. On Linux ARM (`55ef8f437`), even when the runtime condition evaluated to the 4-pass branch for unmasked rows, the extra dead branch in the lambda caused a ~10% slowdown (`0.90x`). Similarly, on Xeon 6975P-C (`b50a2cf85` vs `9488fe7d4`), adding the two-path branch caused `65536x64` to drop to `0.92x`.
- **Finding 2 (Shared-runner jitter on `65536x64`):** Even when `65536x64` executed `master`'s exact 4-pass code (under `size <= 128` or `size <= 64`), shared CI runners still reported `0.96x` on Xeon 8573C and i7-8700B in one run (`46819771729`) and `1.03x–1.20x` in the next (`46842752005`).

### Experiment B: Single compile-time path per target (`9bbcb7036` / `04a60da01`)
When compiling a single code path per target (fused loop on x86/Apple, verbatim 4-pass on Linux ARM), CI run `46703963850` / `46839882801` produced:

| case | EPYC 7763 (`ubuntu-22.04`) | EPYC 9V74 (`ubuntu-24.04`) | i7-8700B (`macos-15-intel`) | Apple M1 (`macos-15`) | ARM (`ubuntu-22.04-arm`) | ARM (`ubuntu-24.04-arm`) |
|---|---|---|---|---|---|---|
| `softmax 100x512` | **1.09x–1.10x** | **1.02x** | **1.04x–1.09x** | **1.13x** | **1.00x** | **1.00x** |
| `masked_softmax` | **1.21x** | **1.13x** | **1.05x–1.17x** | **1.03x** | **1.00x** | **1.00x** |
| `65536x64` | **1.06x** | 0.97x | **1.02x–1.16x** | 0.96x | **1.00x** | **1.00x** |
| `33026x127` | **1.00x** | 0.99x | **1.11x–1.28x** | 0.97x | **1.00x** | **1.00x** |
| `8192x512` | **1.09x** | **1.02x** | **1.10x–1.24x** | **1.06x** | **1.00x** | **1.00x** |
| `4194x1000` | **1.11x** | **1.05x** | **1.13x–1.14x** | **1.09x** | **1.00x** | **1.00x** |
| `1024x4096` | **1.11x–1.12x** | **1.06x** | **1.12x–1.13x** | **1.15x** | **1.00x** | **1.00x** |
| `131x32000` | **1.14x–1.15x** | **1.06x** | **1.10x–1.11x** | **1.15x** | **1.01x** | **1.00x** |
| `27x151936` | **1.09x–1.13x** | **1.06x** | **1.13x–1.16x** | **1.14x** | **1.00x** | **1.00x** |

---

## 6. Architectural Discussion: Why `defined(__APPLE__)` Does Not Belong in `src/cpu/kernels.cc`

### User Question:
> in kernel.cc there is no previous `defined(__APPLE__)`  
> why do we need one now?

### Answer & Key Takeaway:
- We **do not** need `defined(__APPLE__)` — `src/cpu/kernels.cc` is an ISA-dispatched kernel file that dispatches purely on `TARGET_ISA` (`AVX512`, `AVX2`, `AVX`, `NEON`, `GENERIC`), never on OS macros.
- `defined(__APPLE__)` was only introduced as a workaround to enable the fused loop on Apple Silicon (`macos-15`, which compiles with `TARGET_ISA == CpuIsa::NEON`) while disabling it on Linux ARM (`ubuntu-arm`, which also compiles with `TARGET_ISA == CpuIsa::NEON`).
- To stay strictly consistent with `src/cpu/kernels.cc`'s architecture without OS macros, there are two clean choices:
  1. **Dispatch by ISA only** (e.g. only fuse on x86 ISAs / `TARGET_ISA != CpuIsa::NEON`, leaving `NEON` on `master`'s 4-pass path so ARM has 1.00x with zero regressions and no OS macros).
  2. **Investigate the GCC vs. Clang `NEON` codegen difference** (why GCC on Linux ARM regressed 2–5% while Clang on Apple Silicon gained 6–15%) so that `NEON` can use a single unified implementation without `#if` guards.

---

## 7. Simplified 13-Line Implementation (Commit `3a9d3ccb7`)

Noticing that in `master`'s `reduce_sum` (`vectorized_map_reduce_all`), `count = size / width` skips `reduce_add` (`if (count > 1)`) and sums sequentially whenever `main == VecType::width`, the two post-loop scalar sum paths collapse into a single 13-line block with no `#if`:

```cpp
            const dim_t remaining = size % VecType::width;
            const dim_t main = size - remaining;
            if (remaining != 0)  // Stored first to not read it back right after a partial store.
              VecType::store(vec_exp_func(VecType::load(x + main, remaining)), y + main, remaining);
            auto vec_sum = VecType::load(0.f);
            for (dim_t j = 0; j < main; j += VecType::width) {
              const auto e = vec_exp_func(VecType::load(x + j));
              VecType::store(e, y + j);
              vec_sum = VecType::add(vec_sum, e);
            }
            auto exp_sum = (main == VecType::width) ? 0.f : VecType::reduce_add(vec_sum);
            for (dim_t j = (main == VecType::width) ? 0 : main; j < size; ++j)
              exp_sum += y[j];
```

---

## 8. Root-Cause Analysis of the NEON Regression (`vec_neon.h` & `neon_mathfun.h`)

### User Question:
> regarding the regression in neon, may be we are missing optimized primitives in this hardware or similar?

### Findings in `src/cpu/vec_neon.h`, `third_party/neon_mathfun.h`, and `src/cpu/kernels.cc`:

1. **`third_party/neon_mathfun.h` is a 2011 ARMv7 (32-bit NEON) implementation of `exp_ps`:**
   - **No FMA (`vfmaq_f32`):** The degree-5 Horner polynomial in `exp_ps` (lines 146–205) uses 12 separate `vmulq_f32` + `vaddq_f32` instructions instead of 6 `vfmaq_f32` (fused multiply-add) instructions, and uses `vmlaq_f32` (ARMv7 multiply-accumulate) instead of `vfmaq_f32`.
   - **Software `floorf` instead of ARMv8 `vrndmq_f32`:** Because ARMv7 lacked a vector floor instruction, `exp_ps` emulates `floorf(fx)` with 5 instructions (`vcvtq_s32_f32` -> `vcvtq_f32_s32` -> `vcgtq_f32` -> `vandq_u32` -> `vsubq_f32`). On ARMv8 (`__aarch64__`), `floorf` is a single 1-cycle instruction: `vrndmq_f32(fx)`.
   - **Memory loads (`vld1q_dup_f32`) for polynomial coefficients:** Inside `exp_ps`, the 6 coefficients are loaded from a `static const float cephes_exp_p[6]` array via `vld1q_dup_f32(cephes_exp_p + k)` instead of immediate vector constants (`vdupq_n_f32(...)`), increasing register and load-unit pressure inside loops.
   - **Missing `static inline`:** `v4sf exp_ps(v4sf x)` in `third_party/neon_mathfun.h` is not declared `static inline` (unlike `exp256_ps` in `avx_mathfun.h`, which is `inline`). Under GCC on Linux ARM, calling `exp_ps` inside a fused loop with an accumulator can prevent constant hoisting or cause register spills across `vec_sum = VecType::add(vec_sum, e)`.

2. **`CT2_FFAST_MATH_BEGIN` and Single-Accumulator Dependency Chain on 4-Wide NEON:**
   - In `src/cpu/kernels.cc`, `reduce_sum` is compiled inside `CT2_FFAST_MATH_BEGIN` (`-ffast-math`, line 346), whereas `softmax` is compiled **outside** `CT2_FFAST_MATH_BEGIN`.
   - In `master`'s 4-pass kernel:
     - Pass 2 (`vectorized_unary_transform` for `exp`) has **no loop-carried dependency** between iterations, so the 4-wide NEON pipelines on Neoverse can overlap multiple `exp_ps` calls freely.
     - Pass 3 (`reduce_sum`) is compiled with `CT2_FFAST_MATH_BEGIN` (`-ffast-math`), allowing GCC to auto-unroll the sum loop with multiple independent vector accumulators.
   - In the 3-pass fused loop inside `softmax` (no `-ffast-math`):
     - GCC is forbidden from reassociating `vec_sum = VecType::add(vec_sum, e)` across iterations (strict IEEE floating-point addition order), creating a single loop-carried `fadd` dependency chain every 4 floats and preventing GCC from unrolling/pipelining across iterations.


---

## 9. Resolving the Linux ARM NEON Regression via `static` in `third_party/neon_mathfun.h` + PR #2186 (`vrndmq_f32`)

### Root Cause Confirmed in Disassembly (`base.asm` vs `no_plt`):
- In `third_party/neon_mathfun.h`, all 5 functions (`log_ps`, `exp_ps`, `sincos_ps`, `sin_ps`, `cos_ps`) lacked `static` (unlike `avx_mathfun.h` and `avx512_mathfun.h` where all 5 are `static inline`).
- When compiling `libctranslate2.so` with `-fPIC` on Linux ELF (`ubuntu-22.04-arm`, `ubuntu-24.04-arm`), GCC treated `exp_ps` as an interposable global symbol and emitted a dynamic PLT call (`bl exp_ps@plt`) on every 4 floats, spilling and reloading `vec_sum` to the stack (`str/ldr q1, [sp, #16]`) every iteration.
- Marking `log_ps`, `exp_ps`, `sincos_ps` as `static` and `sin_ps`, `cos_ps` as `static inline` (+ PR #2186 `vrndmq_f32`) eliminated the PLT call and stack spills.

### Verified CI `benchmark_ops` Results (Run `47051864802`, Commit `d119e58cd`):

| `benchmark_ops` case | `ubuntu-22.04-arm` | `ubuntu-24.04-arm` | `mac-mps` (Apple M4 Pro) | `macos-15` (Apple M1) | `ubuntu-22.04` (Xeon 8370C) | `ubuntu-24.04` (Xeon 6975P-C) |
|---|---|---|---|---|---|---|
| `softmax` (100x512) | **1.16x** | **1.15x** | **1.28x** | **1.31x** | **1.08x** | **1.00x** |
| `masked_softmax` | **1.14x** | **1.16x** | **1.05x** | **1.13x** | **1.04x** | **1.06x** |
| `softmax 65536x64` | **1.13x** | **1.13x** | **1.13x** | **1.11x** | 0.97x | 0.96x |
| `softmax 33026x127` | **1.12x** | **1.13x** | **1.23x** | **1.01x** | **1.04x** | **1.01x** |
| `softmax 8192x512` | **1.14x** | **1.07x** | **1.27x** | **1.18x** | **1.03x** | 0.99x |
| `softmax 4194x1000` | **1.10x** | **1.13x** | **1.29x** | **1.43x** | **1.07x** | **1.04x** |
| `softmax 1024x4096` | **1.17x** | **1.14x** | **1.31x** | **1.25x** | **1.08x** | **1.07x** |
| `softmax 131x32000` | **1.19x** | **1.17x** | **1.35x** | **1.23x** | **1.14x** | **1.07x** |
| `softmax 27x151936` | **1.17x** | **1.16x** | **1.33x** | **1.38x** | **1.11x** | **1.06x** |
