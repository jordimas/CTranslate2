# Test plan: same wheel vs same wheel (A/A noise floor)

Generalizes an A/B comparison (fusion ON vs OFF in one wheel). Here both sides run the **identical wheel with identical settings**. Any difference is noise, so the A/A result tells you how large an A/B difference must be before you can trust it.

## Question answered

If I run the same build twice with the same inputs, how far apart do the timings and outputs land, and how often does a "win" or "regression" appear by chance?

## Fixed setup

Same committed release gate (`tools/release-gates/run_gate.py`, pinned SHA), same wheel (record SHA-256), same dataset and model revisions, same dependencies, same thread settings (2 threads), same alternating pair order, and a fresh process per measurement with one warm-up.

## What changes

| Item | A/B | A/A (this plan) |
|---|---|---|
| Side 1 / side 2 | baseline / candidate wheel | the same wheel on both sides (`--aa`), labelled `A1` / `A2`. |
| Expected speedup | unknown | exactly 1.00x |
| Expected transcripts | may differ | must be identical (WER 0) |

Implementation: `run_gate.py --aa` uses the candidate wheel as the baseline too and keeps the alternating order; `--pairs N` sets the number of pairs. Commit the script and use that SHA for every run.

## Protocol

1. Pick one wheel and one machine. Record the wheel SHA-256, harness SHA, CPU model, OS, load average, and power/thermal state.
2. Put exactly one CPython 3.12 wheel in `candidate-wheels/` and run `python tools/release-gates/run_gate.py --aa --candidate-wheel-pattern "candidate-wheels/*.whl" --pairs 12`.
3. Use many more pairs than the A/B run. Four pairs cannot estimate noise. Use at least 12 pairs per model and compute type (`--runs 12`), and 20 where the time allows. Keep the alternating order A1/A2, A2/A1, ...
4. Cover the same matrix as the release gate: Whisper tiny, opus-mt-en-de and Gemma 3 270M, with the `default` and `auto` compute types.
5. Repeat the whole A/A on three occasions: back to back, after a reboot, and at a different time of day. This separates within-run noise from between-session drift.
6. Repeat on each machine (M4 Pro, Ryzen AI Max+ 395, i9-9880H, EPYC 7B13, CI runners). The i9-9880H showed the largest spread, so run it first.

## Metrics

For each model and compute type:

- Per-pair ratio `r_i = A1_i / A2_i`, the median ratio, and its spread (min, max, IQR).
- Mean, standard deviation, and coefficient of variation (CV) of each side.
- Position bias: median of `A1/A2` over pairs where A1 ran first versus pairs where A2 ran first. A gap between the two means order effects such as thermal throttling or cache state.
- Drift: slope of latency against pair index, to expose thermal throttling or background load.
- Output agreement: exact text match and WER for every pair. Any mismatch inside an A/A run means the build is non-deterministic and A/B text differences cannot be attributed to the change.
- Bootstrap 95% confidence interval of the median ratio. Its width is the minimum detectable effect.
- False-positive rate: with the A/B decision rule (for example "speedup outside the observed spread counts as a win"), count how often A/A trips it. Simulate by resampling groups of 4 pairs (the A/B run size) from the 12-20 pairs.

## Decision rules

- **Noise floor** per machine and configuration: the half-width of the 95% CI of the A/A median ratio, from the worst of the three sessions.
- An A/B result is trustworthy only if its speedup lies outside that floor, its direction matches in all repeated sessions, and the order-bias check passes.
- For any configuration whose A/A CV exceeds about 2%, or whose A/A false-positive rate exceeds 5%, treat A/B timings there as inconclusive until the machine is quieter, pinned, or has more pairs.
- If A/A transcripts ever differ, fix determinism first (thread count, GEMM backend, MKL conditional numerical reproducibility).

## Report

Per machine and configuration: wheel SHA-256, harness SHA, raw JSON, the table above (median ratio, 95% CI, CV, position bias, drift, text agreement), and the resulting noise floor. Then re-read earlier A/B results against these floors. For example, the 1-3% speedups on EPYC and the +/-5-8% swings on the i9-9880H are expected to fall inside the noise floor, and this plan tests that.

## How the benchmark is run and reported

1. Start a new A/A job in https://github.com/jordimas/CTranslate2/ (push a change to `.github/aa-benchmark.json` on `aa-benchmark-plan`, which sets the wheel run ID, pairs, `limit` and `bleu_limit`). Every runner runs the same tasks.
2. Wait for all runner jobs to finish. A failed runner does not block the report: it appears as a row with `-` in every cell.
3. Build the report from the finished run: the `report` job of `aa-benchmark.yml` does it in CI, or locally with `python tools/release-gates/report.py --run RUN_ID --wait`.
4. The report is printed as a table in the console (and the CI run summary) and written to `benchmark-report.html`, uploaded as the `benchmark-report` artifact.

Every run is an "A/A benchmark" identified by its date and time (UTC), for example `A/A benchmark 2026-12-03 14:20`. Use this as the title of the run and of its report. Runs are additive: each run adds samples to the same dataset, so results accumulate across days and times instead of replacing each other. The report for a runner combines the measurements of all its runs, which gives more samples per cell and shows the spread between sessions, and it lists the runs it includes (date, time, run ID, commit, wheel run ID). The results start from zero after the models changed and master was merged: runs made before commit `fc7ec5cdd` used other tasks (Whisper small, medium and large-v3, T5Gemma, Gemma 1B) and an older harness, and are not part of the dataset. Runs are combined only when they use the same tasks, settings (pairs, `limit`, `bleu_limit`), wheel and harness commit; otherwise they are reported separately.

Report format:

- One row per runner (`<runner> (<device>)`, for example `hp-amd (cuda)`, `ubuntu-22.04 (cpu)`).
- One column per model: Whisper tiny, opus-mt-en-de and Gemma 3 270M.
- Each cell is the average time and its standard deviation (`avg ± std`) over all measurements of that model on that runner: milliseconds per audio second for Whisper and milliseconds per token for the others. Only the `default` compute type is used so precisions are not mixed.
- A last column, "average ± std", is normalised because the models use different units: each cell is divided by the fastest runner's average for that model, and the column gives the mean and standard deviation (`avg ± std`) of those ratios per runner. 1.00 means fastest on every model.
- A second table below the first (console and `benchmark-report.html`) describes each runner: name, CPU model, logical cores, RAM, operating system, architecture, GPU, Python version, runner type (hosted or self-hosted) and the load average when the job started. Each job collects it with `tools/release-gates/machine_info.py` into `machine.json`, uploaded with its log. A runner without that file shows `-`.
- The table complements, and does not replace, the per-pair noise statistics in the Metrics section.

## Maximizing reliability

Goal: the most reliable comparison possible. Apply these on top of the protocol above, for A/A and for A/B alike.

**Control the machine**
- Use dedicated, idle hardware. On shared CI runners, expect more noise and record it as such.
- Pin threads to physical cores (`taskset`/`numactl` on Linux), leave SMT siblings idle, and set the same pinning for both sides.
- Fix the CPU frequency governor to `performance`, disable turbo if the machine throttles, and log temperature and frequency before and after each run.
- Stop background services, indexers and updaters. Log the load average before every measurement and skip the pair if it exceeds a threshold.
- Warm the page cache and keep the models on local disk, so model loading doesn't affect the timed run. Time only the transcription call.

**Control the design**
- Interleave A and B at the finest granularity (one run each, alternating, with randomized order within blocks) rather than running all of A and then all of B. This cancels drift.
- Use paired statistics (per-pair ratios, Wilcoxon signed-rank test, bootstrap CI of the median ratio). Do not compare unpaired means.
- Pre-register the decision rule and the pair count before looking at results. Do not stop early on a good-looking result.
- Take several timed runs per process (the harness uses one) and report both within-process and between-process variance. Process start-up state such as ASLR and allocator layout is a real noise source.
- Keep one variable changing at a time: same wheel, harness SHA, dependencies, inputs and thread settings. Compare `environment.json` files programmatically and fail the comparison on any difference.

**Control the outputs**
- Check bitwise-identical text and scores (not only WER) and, for the encoder, hashes of the output tensors, in every pair.
- Treat any nondeterminism in A/A as a blocker for A/B conclusions.

**Check the measurement itself**
- Run a canary: a deliberately slowed variant (for example one fewer thread, or an injected 3% delay). The test must detect it. This gives the minimum detectable effect from the other side.
- Run A/A on every machine before any A/B on it, and recompute the noise floor on each new session.
- Publish raw per-run timings, not just medians, so results can be re-analyzed.

**Report with uncertainty**
- State every result as a ratio with a confidence interval and the noise floor beside it. Label anything inside the floor "inconclusive", never "faster" or "slower".
- Replicate any claimed win on at least two machines and in at least two sessions before accepting it.

## Benchmark models and open items

The A/A runs use these tasks, all through `tools/release-gates/run_gate.py --aa`:

| Model | Task | Notes |
|---|---|---|
| Whisper tiny | `whisper_wer` | the release gate's Whisper task |
| `Helsinki-NLP/opus-mt-en-de` | `opus_bleu` | encoder-decoder `ctranslate2.Translator` |
| `unsloth/gemma-3-270m` | `gemma_generation` | decoder-only `ctranslate2.Generator` |

Runners: ubuntu-22.04, ubuntu-22.04-arm, windows-2022, hp-amd (cpu and cuda via ROCm), mac-intel (cpu) and mac-mps (cpu and mps).

Open items:

- Earlier runs are not part of this plan: every result comes from a new run with the configuration above.
- Intel macOS needs `micromamba` on the runner and has not produced data yet.
- The harness prints only medians. Add per-pair ratios, CV, bootstrap CI of the median ratio, position bias and drift, and write raw timings to JSON.
