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

## Results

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

## 2026-11-30 — CPU tiled online-softmax prototype

The experimental `CT2_CPU_FUSED_ATTENTION=online` path uses 128-query and 256-key tiles with a running softmax maximum, normalizer, and output accumulator. For the large-v3 encoder, FP32 score scratch is 128 KiB per worker versus 375 KiB for the existing 64-query OpenBLAS path at this revision.

Whisper large-v3 used `int8_float32` on eight distinct cores of an AMD EPYC 7B13, with OpenBLAS 0.3.13 for FP32 GEMMs and Ruy for INT8 GEMMs. Each mode ran in a separate process with one warm-up and three timed repetitions. Transcription used beam 5, language English, and temperature 0. The original clip was unavailable. The replacement was the first 60 seconds of concatenated LibriSpeech dummy validation utterances `1272-128104-0000` through `1272-128104-0004`. Encoder-only measurements used a fixed 3,000-frame input from the first 30 seconds. Times are mean ± sample standard deviation in seconds.

| Mode | 60 s transcription | Latency improvement vs regular | Fixed-input encoder | Output tokens | WER vs regular |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular attention | 63.43 ± 0.17 | 0.00% | 5.88 ± 0.08 | 219 | 0.0000 |
| Existing fused attention | 108.81 ± 0.44 | -71.54% | 5.68 ± 0.14 | 423 | 0.6463 |
| Tiled online softmax | 63.02 ± 0.77 | +0.65% | 5.53 ± 0.03 | 221 | 0.0476 |

All four runs in each mode agreed on text, tokens, and segment timestamps within that mode. The modes produced different transcripts and different fixed-input encoder output bits. WER measures agreement with the regular path on this clip. The end-to-end timing difference against existing fusion includes substantially different decoding work. The encoder-only timing compares fixed work. Online softmax stays opt-in.

The masked and unmasked FP32 test passed with online softmax enabled. The default-mode CPU parity and fallback tests also passed with this build. The oneDNN-specific test was skipped because the build used OpenBLAS and Ruy.

The experiment's local work directory holds the benchmark runners `attention-benchmark.py` and `attention-benchmark-encoder.py`, raw `attention-{0,1,online}.json` transcription results, and `attention-encoder-{0,1,online}.json` encoder results.

## 2026-11-30 — Whisper matrix with separate master build

This reruns the four Whisper workloads in **Models covered**. All three variants used the same 60-second English LibriSpeech clip described above, eight EPYC 7B13 physical cores (affinity 0–7), OpenBLAS 0.3.13 for FP32 GEMMs, and Ruy for INT8 GEMMs. CTranslate2 and OpenMP used eight threads. OpenBLAS used one thread per GEMM. Each process ran one warm-up and three timed transcriptions at beam 5 and temperature 0. Timing includes transcription and segment iteration and excludes file decoding and model loading. Master `af9cb4e8` was built separately with the same CPU options. The branch build used `873d0ecc` with a local online-softmax prototype available through its explicit setting. Each worker checked which shared library was loaded and verified the model's compute type. The clip and backends differ from the historical EPYC matrix above.

| Model | Compute | Master (s) | Branch fused (s) | Online (s) | Branch latency improvement | Online latency improvement | RTF (master / branch / online) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | int8_float32 | 38.20 ± 0.64 | 36.69 ± 0.24 | 37.26 ± 0.23 | +3.96% | +2.47% | 0.637 / 0.611 / 0.621 |
| medium | float32 | 120.73 ± 0.17 | 120.20 ± 0.21 | 119.73 ± 0.78 | +0.43% | +0.83% | 2.012 / 2.003 / 1.995 |
| large-v3 | int8_float32 | 62.70 ± 0.19 | 109.74 ± 0.46 | 62.26 ± 0.36 | -75.01% | +0.70% | 1.045 / 1.829 / 1.038 |
| large-v3 | float32 | 415.25 ± 0.76 | 411.14 ± 1.07 | 411.21 ± 1.85 | +0.99% | +0.97% | 6.921 / 6.852 / 6.853 |

Times are mean ± sample standard deviation. Positive latency improvement is lower latency than master. RTF is transcription time divided by 60 seconds.

| Model | Compute | Mode | Output tokens | WER vs master | Same text, tokens and timestamps as master | Repeat agreement (warm-up and timed runs) |
| --- | --- | --- | ---: | ---: | --- | --- |
| medium | int8_float32 | master | 207 | 0.0000 | yes | yes |
| medium | int8_float32 | fused | 209 | 0.0274 | no | yes |
| medium | int8_float32 | online | 200 | 0.0616 | no | yes |
| medium | float32 | master | 201 | 0.0000 | yes | yes |
| medium | float32 | fused | 201 | 0.0000 | yes | yes |
| medium | float32 | online | 201 | 0.0000 | yes | yes |
| large-v3 | int8_float32 | master | 219 | 0.0000 | yes | yes |
| large-v3 | int8_float32 | fused | 423 | 0.6463 | no | yes |
| large-v3 | int8_float32 | online | 221 | 0.0476 | no | yes |
| large-v3 | float32 | master | 220 | 0.0000 | yes | yes |
| large-v3 | float32 | fused | 220 | 0.0000 | yes | yes |
| large-v3 | float32 | online | 220 | 0.0000 | yes | yes |

WER compares the last timed transcript in each mode with master's last timed transcript. Exact and repeat agreement also compare tokens and segment times. Raw samples, model transcripts, logs, and the runner are in the experiment's local `attention-whisper-matrix/` directory.
