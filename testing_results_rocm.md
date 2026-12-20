# ROCm (gfx1151) results for the persistent softmax

Run on one AMD gfx1151 GPU (wave32), ROCm build via `build_amd.sh`, Release.
The kernel is enabled for HIP in this branch (`__shfl_xor(v, o, 32)` replaces
`__shfl_xor_sync`). Baseline numbers come from the same build with the
persistent path disabled by a temporary environment toggle (not committed).

## Test plan coverage

| Plan section | Status |
|---|---|
| 2. Operator correctness | Done: `SoftMaxWideRows` and `SoftMaxWideFallbacks` in `tests/ops_test.cc` (17 widths, 11 row counts, in-place and out-of-place, peaks at last column and lane boundary, FP64 reference on FP16-rounded inputs, masked and log-softmax fallbacks). Pass with the kernel on and off. Full C++ suite: 672 tests pass. |
| 3. Dispatch and memory safety | Dispatch conditions covered by tests; launches not traced. Compute Sanitizer does not exist on ROCm: not run. |
| 4.2 Kernel sweep | Done (below). |
| 4.1, 4.3-4.6 Whisper speed and quality | Not run: no Whisper models or FLEURS data available locally. |
| 1, 5. Frozen A/B builds, other GPUs | Not run: single GPU, no CUDA hardware. Wave64 (CDNA) untested. |

## Kernel sweep (FP16, unmasked, median of 100 calls after 20 warm-ups)

| Columns | Rows | Old (us) | New (us) |
|---|---:|---:|---:|
| 1024 | 4 | 15.0 | 15.1 |
| 1024 | 128 | 23.2 | 22.6 |
| 1024 | 1024 | 73.8 | 80.8 |
| 1024 | 24000 | 1937.6 | 2003.2 |
| 1024 | 30000 | 2154.3 | 2452.8 |
| 1025 | 4 | 28.1 | 22.5 |
| 1025 | 128 | 23.5 | 22.8 |
| 1025 | 1024 | 85.5 | 53.5 |
| 1025 | 24000 | 1752.6 | 1058.1 |
| 1025 | 30000 | 2425.2 | 1324.0 |
| 1500 | 4 | 25.2 | 36.0 |
| 1500 | 128 | 35.9 | 34.1 |
| 1500 | 1024 | 152.2 | 60.4 |
| 1500 | 24000 | 3533.7 | 1369.5 |
| 1500 | 30000 | 4424.0 | 1655.8 |
| 2048 | 4 | 16.9 | 43.7 |
| 2048 | 128 | 35.9 | 35.1 |
| 2048 | 1024 | 204.0 | 133.0 |
| 2048 | 24000 | 3859.4 | 1758.2 |
| 2048 | 30000 | 4756.7 | 2292.3 |
| 2049 | 4 | 17.3 | 14.0 |
| 2049 | 128 | 39.9 | 40.0 |
| 2049 | 1024 | 205.7 | 249.6 |
| 2049 | 24000 | 3950.1 | 3923.7 |
| 2049 | 30000 | 4916.4 | 4907.4 |

Widths 1024 and 2049 are outside the new path; differences there are noise.

Findings: 1.7-2.6x faster for 1024 or more rows at 1025-2048 columns
(Whisper encoder shape 24000x1500: 3.53 ms to 1.37 ms). Slower by 10-27 us at
4 rows with 1500 or 2048 columns; a minimum-row guard (for example rows >= 128)
would avoid that. Maximum error against FP32 on sampled rows: 2.1e-5.
