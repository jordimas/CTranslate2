# ARM NEON (`vec_neon.h` & `neon_mathfun.h`) Bugs and Optimization Opportunities

Date: 2026-12-02

During the CPU `softmax` investigation, inspecting `src/cpu/vec_neon.h`, `third_party/neon_mathfun.h`, and `src/cpu/kernels.cc` revealed several NEON-specific accuracy and performance issues affecting `softmax`, `log_softmax`, `gelu`, `swish`/`silu`, `tanh`, `erf`, `layer_norm`, and `rms_norm` on ARM64 CPUs (Neoverse and Apple Silicon).

---

## 1. Accuracy Bug: `Vec<float, NEON>::rcp` Uses Raw 8-bit Estimate `vrecpeq_f32` (`src/cpu/vec_neon.h`)

In `src/cpu/vec_neon.h` (line 99):

```cpp
static inline value_type rcp(value_type a) {
  return vrecpeq_f32(a);
}
```

### Problem
- On ARM NEON, `vrecpeq_f32` (`frecpe`) computes only a rough **8-bit / ~12-bit initial reciprocal estimate** with a relative error of up to $\sim 2 	imes 10^{-3}$ (~2.5 decimal digits of precision).
- ARM designed `vrecpeq_f32` to be followed by 1–2 Newton-Raphson refinement steps using `vrecpsq_f32` (`frecps`), or on ARMv8 (`__aarch64__`) replaced by hardware vector division `vdivq_f32(vdupq_n_f32(1.0f), a)`.
- Any kernel calling `Vec<float, TARGET_ISA>::rcp` silently loses precision on ARM compared to `GENERIC` (`1.0f / a`) or x86.

### Fix
Either use hardware division on ARMv8:
```cpp
static inline value_type rcp(value_type a) {
  return vdivq_f32(vdupq_n_f32(1.0f), a);
}
```
or add Newton-Raphson refinement steps (`vrecpsq_f32`):
```cpp
static inline value_type rcp(value_type a) {
  auto r = vrecpeq_f32(a);
  r = vmulq_f32(vrecpsq_f32(a, r), r);
  r = vmulq_f32(vrecpsq_f32(a, r), r);
  return r;
}
```

---

## 2. Outdated ARMv7 `exp_ps`, `log_ps`, and `sincos_ps` in `third_party/neon_mathfun.h`

`third_party/neon_mathfun.h` is a 2011 port written for 32-bit ARMv7 (Cortex-A8/A9) before ARMv8 (`__aarch64__`) existed. It impacts every transcendental operation (`softmax`, `log_softmax`, `gelu`, `silu`/`swish`, `erf`, `sin`, `cos`).

### Problems
1. **Missing `static inline` on `exp_ps`, `log_ps`, `sincos_ps`, `sin_ps`, `cos_ps`:**
   - Unlike `third_party/avx_mathfun.h` and `third_party/avx512_mathfun.h` (where math functions are declared `inline`), the functions in `neon_mathfun.h` have non-inline external linkage.
   - Under GCC on Linux ARM64, calling `exp_ps` inside a fused loop can fail to hoist constant vectors out of the loop or cause register spills across loop-carried accumulators.
2. **5-instruction software `floorf` instead of ARMv8 `vrndmq_f32` (`frintm`):**
   - Because ARMv7 lacked a vector floor instruction, `exp_ps` emulates `floorf(fx)` in 5 instructions:
     ```cpp
     tmp = vcvtq_f32_s32(vcvtq_s32_f32(fx));
     v4su mask = vcgtq_f32(tmp, fx);
     mask = vandq_u32(mask, vreinterpretq_u32_f32(one));
     fx = vsubq_f32(tmp, vreinterpretq_f32_u32(mask));
     ```
   - On ARMv8 (`__aarch64__`), `floorf(fx)` is a **single 1-cycle instruction**: `fx = vrndmq_f32(fx);`.
3. **Separate `vmulq_f32` + `vaddq_f32` instead of `vfmaq_f32` (Fused Multiply-Add):**
   - In `exp_ps`, the degree-5 Horner polynomial uses 12 separate `vmulq_f32` and `vaddq_f32` instructions (and ARMv7 `vmlaq_f32` for range reduction) instead of `vfmaq_f32`.
   - In `log_ps`, the degree-8 Horner polynomial uses 18 separate `vmulq_f32` and `vaddq_f32` instructions instead of 9 `vfmaq_f32` instructions.
   - Using `vfmaq_f32` cuts the polynomial instruction count and latency in half and improves rounding accuracy.
4. **Memory loads (`vld1q_dup_f32`) from a `static const float` array in `exp_ps`:**
   - `exp_ps` loads its 6 polynomial coefficients from `static const float cephes_exp_p[6]` via `vld1q_dup_f32(cephes_exp_p + k)` instead of `vdupq_n_f32(...)`, adding unnecessary load-unit pressure inside vector loops.

---

## 3. Store-Forwarding Stalls in Partial `load(ptr, count)` and `store(value, ptr, count)` (`src/cpu/vec_neon.h`)

In `src/cpu/vec_neon.h` (lines 31–40 and 63–71):

```cpp
static inline value_type load(const float* ptr, dim_t count, float default_value = 0) {
  if (count == width) {
    return vld1q_f32(ptr);
  } else {
    __ct2_align16__ float tmp_values[width];
    std::fill(tmp_values, tmp_values + width, default_value);
    std::copy(ptr, ptr + count, tmp_values);
    return vld1q_f32(tmp_values);
  }
}

static inline void store(value_type value, float* ptr, dim_t count) {
  if (count == width) {
    vst1q_f32(ptr, value);
  } else {
    __ct2_align16__ float tmp_values[width];
    vst1q_f32(tmp_values, value);
    std::copy(tmp_values, tmp_values + count, ptr);
  }
}
```

### Problem
- Whenever a row size is not a multiple of 4 (`count` $\in \{1, 2, 3\}$), `load` writes 4 scalar floats to a 16-byte stack buffer (`tmp_values`) and immediately reads them back with a 128-bit vector load `vld1q_f32(tmp_values)`.
- Likewise, `store` writes a 128-bit vector to `tmp_values` on the stack and immediately reads 1–3 scalar floats back from `tmp_values`.
- Writing scalar stores and immediately reading a wide vector (or vice versa) on the same address triggers a **store-to-load forwarding stall** (~5–10 cycles) on ARM cores.

### Fix
Load and store partial tails (`count` $\in \{1, 2, 3\}$) directly using NEON lane intrinsics without bouncing through the stack:
- **Load (`count` $\in \{1, 2, 3\}$):**
  ```cpp
  value_type v = vdupq_n_f32(default_value);
  if (count == 1) {
    return vld1q_lane_f32(ptr, v, 0);
  } else if (count == 2) {
    return vcombine_f32(vld1_f32(ptr), vget_high_f32(v));
  } else if (count == 3) {
    value_type lo = vcombine_f32(vld1_f32(ptr), vget_high_f32(v));
    return vld1q_lane_f32(ptr + 2, lo, 2);
  }
  ```
- **Store (`count` $\in \{1, 2, 3\}$):**
  ```cpp
  if (count >= 2) {
    vst1_f32(ptr, vget_low_f32(value));
    if (count == 3)
      vst1q_lane_f32(ptr + 2, value, 2);
  } else if (count == 1) {
    vst1q_lane_f32(ptr, value, 0);
  }
  ```

---

## 4. Narrow 4-Wide Single-Accumulator Loops Outside `CT2_FFAST_MATH_BEGIN` (`src/cpu/kernels.cc`)

### Problem
- Because NEON vectors are only **4 floats wide (128-bit)** (compared to 8 floats on AVX2 and 16 floats on AVX-512), a single-accumulator loop outside `CT2_FFAST_MATH_BEGIN` (such as fused `softmax` or `reduce_logsumexp`) cannot be auto-unrolled or reassociated by GCC.
- Every iteration (every 4 floats) is serialized on a single loop-carried `fadd v_sum, v_sum, v_e` dependency chain, leaving the multiple SIMD execution pipes of modern ARMv8 cores (Neoverse N1/N2/V1/V2, Apple M1–M4) underutilized.
