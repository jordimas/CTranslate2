# Test plan: CPU fused attention

Check that the candidate speeds up Whisper medium and large-v3 without changing transcripts or slowing down the baseline. Test production wheels first. Use [the design and platform matrix](fused_attention.html) to see which configurations still need data.

## Use one committed harness

Always use the checked-in [benchmark script](tools/benchmark_encoder_fuse.py). Pin its commit separately from the baseline and candidate builds. Keep the same harness, dependencies, inputs, settings, and CPU allocation across both sides. If you change the harness, commit the change and rerun both sides. Use the same revision for later repeats.

## Production wheels (CI)

Manually run [CI](.github/workflows/ci.yml) with `cpu-attention-benchmark=true` and `cpu-attention-wheel-run=46420723975`. This runs only the benchmark and downloads the same prebuilt wheels used by local testers. The committed [wheel runner](tools/release-gates/benchmark_cpu_attention.py) uses the shared harness to compare fusion on and off in the **same wheel**. It runs four alternating pairs per configuration: medium and large-v3 in `float32` and `int8_float32`, with 60 s of English LibriSpeech, two threads, beam 5, and temperature 0.

Download the `cpu-attention-<runner>` artifacts and record the run ID. For comparisons across runs, use `environment.json` to verify the commit, input and model revisions, and dependencies. Check that the benchmark job, wrapper, harness, and helpers are unchanged. These timings measure the effect of fusion in the candidate wheel; they do not compare it with PyPI or `master`.

## Shared protocol for every machine

1. **Download the wheel. Never build it locally.** Use only a CPython 3.12 wheel from [Actions run 46420723975](https://github.com/jordimas/CTranslate2/actions/runs/46420723975), built at `62a5991746ea78899691be3d2f0ef6614c32da8c`. On the run page, download the `python-wheels-*` artifact matching your OS and architecture. Choose the `cp312-cp312` wheel inside it and record its filename and SHA-256. If the matching artifact or wheel is unavailable, mark that configuration untested. This run provides candidate wheels only; the shared comparison is fusion on/off in that same wheel.
2. **Reuse one CI input artifact.** The coordinator shares `librispeech-60s.f32` and `environment.json` from one `cpu-attention-<runner>` artifact. Put both files in `inputs/`. Record the artifact's run ID and the full commit SHA of the shared runner and harness. Pin that SHA independently of the wheel commit. For dependencies, use the runner's CI requirements; compare the recorded package versions with the CI artifact and use shared platform-specific pip constraints if needed to match transitive versions.
3. **Prepare the run.** Create and activate a clean Python 3.12 virtual environment. From the repository, set `HARNESS_SHA` to the full commit SHA used for the CI benchmark, which must include the runner's `--inputs-dir` option. Check it out once:

   ```sh
   git worktree add --detach ../ct2-benchmark-harness "$HARNESS_SHA"
   ```

   In PowerShell, use `$env:HARNESS_SHA` if set as an environment variable. From the original checkout, put exactly one downloaded `cp312-cp312` wheel in `candidate-wheels/`. Run on an idle machine with no manual CPU affinity, CPU ISA, or GEMM backend overrides.
4. **Run the same wheel runner as CI.** It installs the wheel and CI dependencies, verifies the audio checksum, and fetches the recorded model revisions. It sets the same benchmark arguments and thread limits as CI. Run this from the original checkout in either a POSIX shell or PowerShell:

   ```text
   python -u -X utf8 ../ct2-benchmark-harness/tools/release-gates/benchmark_cpu_attention.py --inputs-dir inputs > benchmark.log 2>&1
   ```

5. **Return `attention-results/` and `benchmark.log`.** Include the reference artifact ID, harness SHA, and CPU model. `environment.json` records the wheel hash, audio hash, model revisions, Python version, packages, and thread limits. Compare wheel hashes for matching platforms and flag differences in inputs, dependencies, or run conditions.

Both paths run four pairs per model and compute type: ON/OFF, OFF/ON, ON/OFF, OFF/ON. Each measurement starts a fresh process with one warm-up and one timed run. Fusion on/off isolates its effect in the candidate wheel. A separate comparison with `master` is needed to check for regressions against `master`.

## Match a real deployment

Run the two-thread CI profile as a common reference. In a separate run directory, repeat with the thread count your application actually uses. Pass `--user-threads 0` if it leaves `cpu_threads` at the faster-whisper default. If you have no target deployment and the machine has at least four physical cores available, use `--user-threads 4` as a desktop or server comparison. Keep the same wheel and reference inputs. Use the deployment's CPU affinity and environment settings if it sets them; this profile leaves backend thread limits unchanged. Record the application's settings and keep these results separate from the CI profile.

This changes CPU settings while holding the workload and decoding options fixed. The shared workload uses one transcription at a time; batched or concurrent production traffic needs a separate test.

## Additional local workloads

Keep source builds and non-Whisper runs separate from the shared wheel results. For source builds, use the same CPU build flags for both revisions and verify each Python environment loads the intended CTranslate2 library. For non-Whisper models, reuse the same conversions and pin `torch` and a Transformers 5.x release in both environments.

| Model (`--models` name) | Workload | Compute types |
|---|---|---|
| Whisper (`medium`, `large-v3`) | 60 s of audio, beam 5 | `float32`, `int8_float32` |
| NLLB distilled 600M (`nllb`) | Batch 4 × 512 source tokens; greedy, up to 128 output tokens | `float32`, `int8_float32` |
| XLM-R base (`xlm-roberta`) | Encoder forward pass, batch 4 × 512 tokens | `float32`, `int8_float32` |
| Gemma 3 4B IT (`gemma-3-4b`) | Batch 4 × 512 prompt tokens, up to 32 generated tokens | `int8_float32` |

## Report and interpret results

Save the raw JSON, exact command, harness and build SHAs, build flags, dependency versions, model revisions, audio checksum, OS, CPU, GEMM backends, and threading setup. Report median latency and speedup (unfused median divided by fused median), plus mean, standard deviation, and Whisper real-time factor. The JSON keeps the timing and output for each pair. Check every pair for exact text agreement and WER, or maximum difference of pooled encoder vectors. This does not measure ground-truth accuracy unless a reference is supplied.

Check for transcript changes and slower configurations before calling a result a win. For noisy or close results, repeat on an idle machine and reverse the build order manually: master then candidate, then candidate then master. Report the result as inconclusive if the difference remains within run-to-run variation. Only compare local and CI timings if workload and settings match.

## Coverage to fill

- Run the shared wheel protocol on the available production platforms, including Linux arm64, macOS arm64 with the thread pool, and Intel x86-64.

## Version 2: small-operation parallel threading

Version 2 adds serial execution for quantization with at most 8 rows and 65,536 elements, and GEMM output conversion with at most 8 rows and 8,192 elements. Larger operations keep the existing scheduling. Matrix multiplication threading is unchanged.

Benchmark Version 2 across every machine used for Version 1. Compare Version 1 and Version 2 with fusion enabled in both, using the same pinned harness, inputs, model revisions, dependencies, thread settings, and production build configuration. Alternate version order across four pairs. Record both wheel hashes and build commits. The existing fusion ON/OFF comparison remains a separate check; it does not isolate this scheduling change.

Pick up the Version 2 production wheels from [GitHub Actions run 46470253571](https://github.com/jordimas/CTranslate2/actions/runs/46470253571). Record each wheel's SHA-256 and build commit when pinning them. Do not use the Version 1 wheel from run `46420723975` as the Version 2 candidate.

| Machine | Version 1 vs Version 2 | Status |
|---|---|---|
| Apple M4 Pro, macOS arm64 | medium / large-v3, FP32 / INT8 | Pending |
| AMD Ryzen AI Max+ PRO 395, Linux x86-64 | medium / large-v3, FP32 / INT8 | Pending |
| Intel Core i9-9880H, macOS x86-64 | medium / large-v3, FP32 / INT8 | Pending |
| AMD EPYC 7B13, Linux x86-64 | medium / large-v3, FP32 / INT8 | Complete: two-thread production-wheel comparison below |
| CI runners: Linux x86-64 / arm64, macOS arm64 / Intel, Windows x86-64 | medium / large-v3, FP32 / INT8 | Pending |

Local EPYC source-build evidence, separate from the shared production-wheel protocol: English 60-second audio, INT8, beam 5, eight physical cores pinned to CPUs 0-7, oneDNN 3.1.1, fusion enabled. Same experimental library with the thresholds disabled/enabled, one warm-up and three timed runs per configuration; mean and sample standard deviation. Every transcription segment and score and the encoder hashes matched. These results do not replace the machine matrix above.

| Whisper model | Compute | Version 1 avg (s) | Version 1 std | Version 2 avg (s) | Version 2 std | Speedup | Quality |
|---|---|---:|---:|---:|---:|---:|---|
| medium | `int8_float32` | 32.42 | 0.80 | 28.36 | 0.95 | 1.143× | Exact |
| large-v3 | `int8_float32` | 108.81 | 0.44 | 99.35 | 2.43 | 1.095× | Exact |

## Version 1 results

These results describe the original fused-attention implementation, before the small-operation parallel threading thresholds were added. Keep them as the Version 1 reference; the new thresholds are not included in the wheel measurements below.

[GitHub benchmark run 46432398812](https://github.com/jordimas/CTranslate2/actions/runs/46432398812) uses harness `78d5787a` and the pinned wheel artifacts. Runner results are pending.

Local: Apple M4 Pro, macOS 15.7.7 arm64, Accelerate (FP32) and Ruy (INT8), Python 3.12.16, two threads. The wheel SHA-256 is `d21d94cc995edebbcab789ec3ed9750948369b1631fc12d7d66503e1fc8a4f5c`. The local runner generated the LibriSpeech input; verify its SHA-256 (`e1cacf6d2337dbd7cd163e59b3cba20887a60c2363e641c826ec34433eadfffb`) against the CI artifact before comparing. Model revisions: medium `08e178d48790749d25932bbc082711ddcfdfbc4f`, large-v3 `edaa852ec7e145841d8ffdb056a99866b5f0a478`.

These comparisons measure the effect of enabling fusion in the same wheel. Negative latency change means faster.

| Whisper model | Compute | ON median (s) | OFF median (s) | Latency change | Speedup | Identical transcripts |
|---|---|---:|---:|---:|---:|---:|
| medium | `int8_float32` | 25.93 | 27.04 | −4.1% | 1.04× | 4/4 |
| medium | `float32` | 26.25 | 30.42 | −13.7% | 1.16× | 4/4 |
| large-v3 | `int8_float32` | 49.48 | 50.54 | −2.1% | 1.02× | 4/4 |

Large-v3 FP32 is still running locally. Background desktop activity may affect the smaller differences.

Local: AMD Ryzen AI Max+ PRO 395 (16 cores / 32 threads), Linux 7.0 x86-64, oneDNN for both SGEMM and int8 GEMM (not Intel, so MKL is off), AVX2 kernels selected, Python 3.12.12, two threads, run on 2026-11-30 with no CPU pinning. The wheel is `ctranslate2-4.9.1-cp312-cp312-manylinux_2_27_x86_64` from [Actions run 46420723975](https://github.com/jordimas/CTranslate2/actions/runs/46420723975), SHA-256 `1679ed0d51d35bf183829070cf44ab5f0ca23d71e203877cac36be32e74b2874`. Harness `d503dce0f` (checked out as a separate worktree, run from a work directory outside the repository). The local runner generated the LibriSpeech input and its SHA-256 (`e1cacf6d2337dbd7cd163e59b3cba20887a60c2363e641c826ec34433eadfffb`) equals the one from the M4 Pro run; the model revisions are the same as above. Deviation: harness `d503dce0f` predates the `requests` pin (`78d5787a3`), so `requests` 2.34.2 was installed into the clean virtual environment by hand after the first attempt failed with `ModuleNotFoundError: No module named 'requests'`; no timing from that attempt is kept. `environment.json` has `commit: null` because `GITHUB_SHA` is not set locally. Machine load was about 1 at the start.

| Whisper model | Compute | ON median (s) | OFF median (s) | Latency change | Speedup | Identical transcripts |
|---|---|---:|---:|---:|---:|---:|
| medium | `int8_float32` | 18.64 | 20.65 | −9.7% | 1.11× | 4/4 |
| medium | `float32` | 33.58 | 35.60 | −5.7% | 1.06× | 4/4 |
| large-v3 | `int8_float32` | 31.58 | 35.43 | −10.9% | 1.12× | 4/4 |
| large-v3 | `float32` | 110.17 | 112.94 | −2.5% | 1.03× | 4/4 |

Every pair has WER 0.0000 between ON and OFF. The standard deviation of the ON and OFF times is 0.04-0.57 s (0.40 s for large-v3 `int8_float32` OFF), below the difference between them except for large-v3 `float32`, where the 2.8 s gap is about five times the 0.57 s standard deviation of the ON runs but only one repeat of four pairs. Two threads make `float32` large-v3 slower than real time (RTF 1.8). This machine uses the oneDNN whole-head path, so the 64-query block cap in the non-oneDNN path was not exercised.

Local: Intel Core i9-9880H (8 cores / 16 threads), macOS 26.5 x86-64, MKL for SGEMM and int8 GEMM (packed), Python 3.12.16, two threads, run on 2026-11-30 with no CPU pinning. The wheel is `ctranslate2-4.9.1-cp312-cp312-macosx_11_0_x86_64` from [Actions run 46420723975](https://github.com/jordimas/CTranslate2/actions/runs/46420723975), SHA-256 `61d0bac680f9b77356493e0942ae033ef6c1d96aaa10802efec9aa94a3b945c6`. Harness `8300bdc07` (a separate worktree, run from a work directory outside the repository). The local runner generated the LibriSpeech input and its SHA-256 (`e1cacf6d2337dbd7cd163e59b3cba20887a60c2363e641c826ec34433eadfffb`) equals the one from the M4 Pro run; the model revisions are the same as above. Deviation: harness `8300bdc07` predates the `requests` pin (`78d5787a3`), so `requests` 2.34.2 was installed by hand in the clean virtual environment.

| Whisper model | Compute | ON median (s) | OFF median (s) | Latency change | Speedup | Identical transcripts |
|---|---|---:|---:|---:|---:|---:|
| medium | `int8_float32` | 35.62 | 33.74 | +5.6% | 0.95× | 0/4 |
| medium | `float32` | 87.11 | 83.61 | +4.2% | 0.96× | 4/4 |
| large-v3 | `int8_float32` | 101.21 | 102.85 | −1.6% | 1.02× | 0/4 |
| large-v3 | `float32` | 261.27 | 283.61 | −7.9% | 1.09× | 4/4 |

- **Speed is inconclusive.** The standard deviation of the timings is 0.5-0.6 s for medium `int8_float32` (so its +5.6% is larger than the spread) but 6.4-6.7 s for medium `float32`, 19.9 s (ON) and 7.7 s (OFF) for large-v3 `int8_float32`, and 21.8-22.3 s for large-v3 `float32`. The medium `float32` (+4.2%), large-v3 `int8_float32` (−1.6%) and large-v3 `float32` (−7.9%) differences are inside that spread; only the medium `int8_float32` slowdown clearly exceeds it, and four pairs are few. Two threads make large-v3 `float32` slower than real time (RTF 4.3-4.6). There was no gain on this machine, unlike the M4 Pro and Ryzen results above.
- **The `int8_float32` transcripts differ in every pair.** WER between ON and OFF is 0.0274 for medium and 0.0340 for large-v3, the same in all four pairs (the text is deterministic, ON and OFF each give one text). `float32` is identical (WER 0.0000, 4/4). The M4 Pro and Ryzen runs above have identical `int8_float32` transcripts, so this is specific to this machine's MKL path. The cause was not isolated; the plan's EPYC notes found that rounding in the float32 GEMM can change quantized activations, and whether that explains it here was not tested. Not checked: whether the changed transcripts are better or worse.
- **This is the MKL path.** The log selects MKL for SGEMM and int8 GEMM (`CT2_USE_MKL` unset), so the fused kernel here is the query-blocked one, unlike the oneDNN whole-head path on the Ryzen machine.
- Other local work (an interleaved master-vs-branch comparison of source builds on the same machine, 8 threads, 30 s of audio) found the branch 9-15% faster with differing `int8_float32` transcripts; those source builds are not the CI wheel and are not part of this protocol.

### Local Linux x86-64 production-wheel repeat

AMD EPYC 7B13, two threads, no CPU pinning, AVX2, and oneDNN for both FP32 and INT8 GEMMs. Used the CPython 3.12 Linux x86-64 wheel from run `46420723975` (SHA-256 `1679ed0d51d35bf183829070cf44ab5f0ca23d71e203877cac36be32e74b2874`) and the committed harness at `78d5787a368e00f234aebb9e36827bf3d18974d6`. Reused the audio and model revisions from [Linux CI artifact 15394862823](https://github.com/jordimas/CTranslate2/actions/runs/46432398812/artifacts/15394862823). The wheel hash, audio hash, model revisions, dependency versions, and thread settings matched the reference. The local Python version was 3.12.15 (CI used 3.12.16).

| Whisper model | Compute | ON median (s) | OFF median (s) | Latency change | Speedup | Identical transcripts |
|---|---|---:|---:|---:|---:|---:|
| medium | `int8_float32` | 31.49 | 32.39 | −2.8% | 1.03× | 4/4 |
| medium | `float32` | 51.25 | 51.80 | −1.1% | 1.01× | 4/4 |
| large-v3 | `int8_float32` | 92.98 | 93.96 | −1.0% | 1.01× | 4/4 |

| Whisper model | Compute | ON mean ± SD (s) | OFF mean ± SD (s) | RTF (ON / OFF) |
|---|---|---:|---:|---:|
| medium | `int8_float32` | 31.73 ± 0.58 | 32.43 ± 0.28 | 0.529 / 0.540 |
| medium | `float32` | 51.31 ± 0.41 | 51.86 ± 0.69 | 0.855 / 0.864 |
| large-v3 | `int8_float32` | 93.69 ± 1.98 | 93.95 ± 0.56 | 1.562 / 1.566 |

All 12 completed pairs had WER 0.0000. The medium FP32 and large-v3 INT8 median differences are within the observed timing spread. The run stopped after large-v3 INT8. Large-v3 FP32 is untested in this repeat. Results come from the retained benchmark log because the harness writes the final JSON only when the full matrix finishes.


## Version 2 results

### AMD EPYC 7B13, Linux x86-64 production wheels (2026-12-01)

Compared Version 1 and Version 2 with fusion enabled in both. Two threads, no manual CPU affinity or backend/ISA overrides, AVX2, oneDNN for FP32 and INT8 GEMMs, Python 3.12.13. Four alternating version pairs per configuration; each worker used the unchanged committed harness with one warm-up and one timed transcription. English LibriSpeech audio, 60 seconds, beam 5, temperature 0.

Used shared Linux CI input artifact `15394862823` from run `46432398812`. Harness `78d5787a368e00f234aebb9e36827bf3d18974d6`. Audio SHA-256 `e1cacf6d2337dbd7cd163e59b3cba20887a60c2363e641c826ec34433eadfffb`. Model revisions: medium `08e178d48790749d25932bbc082711ddcfdfbc4f`, large-v3 `edaa852ec7e145841d8ffdb056a99866b5f0a478`. All recorded CI dependency versions matched in both clean environments. Python differs from the CI reference (3.12.16); both local environments use 3.12.13.

- Version 1: production wheel from run `46420723975`, build `62a5991746ea78899691be3d2f0ef6614c32da8c`, SHA-256 `1679ed0d51d35bf183829070cf44ab5f0ca23d71e203877cac36be32e74b2874`.
- Version 2: production wheel from run `46470253571`, build `85b9870ba7b75691ca6002ea9504673cfb0d13e7`, SHA-256 `3d8a8b2233b42b1206493c028ca3ab5149d07f8c87a023ea8fa4634b9bf2d373`.

| Model | Compute | V1 median (s) | V2 median (s) | Speedup | Exact transcripts |
|---|---|---:|---:|---:|---:|
| medium | `int8_float32` | 32.86 | 32.87 | 1.000× | 4/4 |
| medium | `float32` | 50.96 | 51.35 | 0.992× | 4/4 |
| large-v3 | `int8_float32` | 97.40 | 95.97 | 1.015× | 4/4 |
| large-v3 | `float32` | 149.17 | 143.64 | 1.038× | 4/4 |

| Model | Compute | V1 mean ± SD (s) | V2 mean ± SD (s) | RTF (V1 / V2) |
|---|---|---:|---:|---:|
| medium | `int8_float32` | 32.86 ± 0.45 | 32.91 ± 0.48 | 0.548 / 0.548 |
| medium | `float32` | 51.14 ± 0.63 | 51.35 ± 0.21 | 0.852 / 0.856 |
| large-v3 | `int8_float32` | 97.40 ± 2.13 | 96.19 ± 1.07 | 1.623 / 1.603 |
| large-v3 | `float32` | 149.25 ± 0.69 | 143.72 ± 0.95 | 2.487 / 2.395 |

All 16 pairs had exact transcript agreement and WER 0.0000. This checks agreement between versions, not ground-truth accuracy. Large-v3 FP32 improved in all four pairs (2.4–4.6% lower latency), with a 5.53 s median gap exceeding the sample standard deviations (0.69 s and 0.95 s). Medium INT8 was unchanged. Medium FP32 was 0.8% slower and large-v3 INT8 was 1.5% faster by median; both gaps are within the observed timing spread, so those speed differences remain inconclusive. These results cover the two-thread reference profile on this machine; other platforms, a separate deployment-thread profile, and fusion ON/OFF checks remain separate coverage.

Raw per-worker JSON (including exact commands and transcripts), stderr logs, version-pair results, summary statistics, and environment metadata are retained under `benchmark-results/cpu-attention-v2/`. The version-comparison wrapper is `run.py`; it invokes the pinned harness worker without modifying it. Full execution log: `benchmark.log`.

### Master vs Version 1 vs Version 2: AMD EPYC 7B13 (2026-12-01)

Production CPython 3.12 Linux x86-64 wheels on the same AMD EPYC 7B13 machine. Two CPU threads, no manual CPU affinity or CPU ISA/GEMM backend overrides; AVX2 and oneDNN for FP32 and INT8 GEMMs. Python 3.12.13 and all CI reference dependency versions matched across the three isolated environments. CI used Python 3.12.16. MKL 2025.3 and oneDNN 3.1.1 are configured in all three wheel workflows.

Reran all three versions together, separately from the earlier V1/V2 measurements. Four rounds per configuration, sequential fresh workers, one warm-up and one timed transcription each. Version order: master/V1/V2, V2/V1/master, master/V2/V1, V1/V2/master. Master uses its existing attention implementation (`CT2_CPU_FUSED_ATTENTION=0`); V1 and V2 use fusion (`CT2_CPU_FUSED_ATTENTION=1`).

Unchanged harness `78d5787a368e00f234aebb9e36827bf3d18974d6`, CI input artifact `15394862823` from run `46432398812`. Reused the same 60-second English LibriSpeech audio (SHA-256 `e1cacf6d2337dbd7cd163e59b3cba20887a60c2363e641c826ec34433eadfffb`), medium revision `08e178d48790749d25932bbc082711ddcfdfbc4f`, and large-v3 revision `edaa852ec7e145841d8ffdb056a99866b5f0a478`. Beam 5, temperature 0, two threads, all four backend thread limits set to 2.

- master: Actions run `46122443775`, build `af9cb4e85b0a25f9e8fcf743fca1d3675be4cb3f`, wheel SHA-256 `f35747fc0c9130bf1fceb795502d996641c0d7c5560eb3bd4bb3b4d5d4576ef9`.
- v1: Actions run `46420723975`, build `62a5991746ea78899691be3d2f0ef6614c32da8c`, wheel SHA-256 `1679ed0d51d35bf183829070cf44ab5f0ca23d71e203877cac36be32e74b2874`.
- v2: Actions run `46470253571`, build `85b9870ba7b75691ca6002ea9504673cfb0d13e7`, wheel SHA-256 `3d8a8b2233b42b1206493c028ca3ab5149d07f8c87a023ea8fa4634b9bf2d373`.

Median latency in seconds. Improvement is `100 × (master median − candidate median) / master median`; positive means faster.

| Model | Compute | Master median | V1 median | V2 median | V1 improvement | V2 improvement | Exact |
|---|---|---:|---:|---:|---:|---:|---:|
| medium | int8_float32 | 33.51 | 32.80 | 32.58 | +2.12% | +2.77% | 4/4 |
| medium | float32 | 51.62 | 51.15 | 51.09 | +0.91% | +1.02% | 4/4 |
| large-v3 | int8_float32 | 98.99 | 95.18 | 96.27 | +3.85% | +2.75% | 4/4 |
| large-v3 | float32 | 145.55 | 144.54 | 145.31 | +0.69% | +0.17% | 4/4 |

| Model | Compute | Master mean ± SD (s) | V1 mean ± SD (s) | V2 mean ± SD (s) | RTF (master / V1 / V2) |
|---|---|---:|---:|---:|---:|
| medium | `int8_float32` | 33.54 ± 0.28 | 32.90 ± 0.49 | 32.76 ± 0.43 | 0.559 / 0.548 / 0.546 |
| medium | `float32` | 51.58 ± 0.24 | 51.17 ± 0.29 | 51.05 ± 0.18 | 0.860 / 0.853 / 0.851 |
| large-v3 | `int8_float32` | 98.71 ± 1.02 | 95.13 ± 0.33 | 96.21 ± 0.24 | 1.645 / 1.586 / 1.604 |
| large-v3 | `float32` | 146.55 ± 2.30 | 144.74 ± 2.53 | 145.29 ± 1.90 | 2.442 / 2.412 / 2.421 |

All 16 rounds (48 fresh workers) completed. Every round produced exactly matching transcripts across all three versions, WER 0.0000 against master. This measures output agreement, not accuracy against a ground-truth transcript.

Both candidates were faster than master in all four INT8 rounds for both models. These modest INT8 gains are larger than the individual sample standard deviations by median gap, but four rounds on one machine do not establish population-level significance. Medium FP32 gains are about 1%; V1 was slightly slower than master in the last round, while V2 was faster in all four. Large-v3 FP32 differences are within the observed timing spread (sample SD 1.90–2.53 s), so that result is inconclusive.

V2 did not consistently improve on V1: by median it was 0.7% faster for medium INT8 and 0.1% faster for medium FP32, but 1.1% slower for large-v3 INT8 and 0.5% slower for large-v3 FP32. V2 was slower than V1 in all four large-v3 INT8 rounds. The earlier isolated V1/V2 run found a 3.7% V2 large-v3 FP32 improvement; this interleaved comparison did not reproduce it. Keep the two runs separate and treat that earlier FP32 gain as unconfirmed.

This covers the two-thread reference workload on this machine. Other thread counts, platforms, batched/concurrent traffic, and a fusion ON/OFF comparison remain separate tests.

Committed artifacts under `benchmark-results/cpu-attention-master-v1-v2/`: `results.json` contains every round's timings, full transcripts, version order, and quality comparisons; `summary.json` contains all statistics; `environment.json` records wheel hashes, commits, dependency versions, platform, CPU, and thread settings; `run.py` invokes the unchanged pinned harness; `benchmark.log` records execution progress. Per-worker commands and stderr logs are also retained locally in that directory. The wrapper reuses the downloaded inputs and V1/V2 environments under `benchmark-results/cpu-attention-v2/`.
### Apple M4 Pro, macOS arm64 production wheels (2026-12-01)

Local: Apple M4 Pro, macOS arm64, Accelerate (FP32) and Ruy (INT8), Python 3.12.16, two threads, run on 2026-12-01 with no CPU pinning; load average about 4 at the start. Version 1 wheel: run `46420723975` (build commit `62a5991746ea78899691be3d2f0ef6614c32da8c`), SHA-256 `d21d94cc995edebbcab789ec3ed9750948369b1631fc12d7d66503e1fc8a4f5c`. Version 2 wheel: run `46470253571` (head `85b9870ba7b75691ca6002ea9504673cfb0d13e7`; the run's overall status is failure, but its macOS arm64 wheel artifact is available), SHA-256 `323c2db996c7c53e95fc6ecc12c83d607f0db5d7a95859eededb950af7553627`. Both are the `cp312-cp312-macosx_11_0_arm64` wheel, each in its own clean virtual environment with `faster-whisper` 1.0.2. Fusion enabled in both. Harness: the worker mode of `tools/benchmark_encoder_fuse.py` at `7509161e`, driven by a local script that alternates version order over four pairs (V1 first, V2 first, V1 first, V2 first); each measurement is a fresh process with one warm-up and one timed run. The audio was generated locally and its SHA-256 (`e1cacf6d2337dbd7cd163e59b3cba20887a60c2363e641c826ec34433eadfffb`) equals the earlier runs; model revisions as above. Deviation: no CI input artifact exists for macOS arm64, so the audio was not reused from one.

| Whisper model | Compute | Version 1 median (s) | Version 2 median (s) | Speedup | V1 SD | V2 SD | Identical transcripts |
|---|---|---:|---:|---:|---:|---:|---:|
| medium | `int8_float32` | 25.71 | 25.69 | 1.001× | 0.05 | 0.38 | 4/4 |
| medium | `float32` | 24.52 | 24.68 | 0.994× | 0.68 | 0.25 | 4/4 |
| large-v3 | `int8_float32` | 48.38 | 47.99 | 1.008× | 0.07 | 0.15 | 4/4 |
| large-v3 | `float32` | 68.38 | 67.40 | 1.015× | 0.66 | 1.43 | 4/4 |

Version 2 is not measurably different from Version 1 on this machine: every speedup is within 1.5% and inside the run-to-run spread, and all 16 pairs give identical transcripts. Four pairs per configuration are few.
