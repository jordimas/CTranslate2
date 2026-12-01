# Test plan: same wheel vs same wheel (A/A noise floor)

Generalizes the A/B plan of PR #15 (`test_plan.md`, fusion ON vs OFF in one wheel). Here both sides run the **identical wheel with identical settings**. Any difference is noise, so the A/A result tells you how large an A/B difference must be before you can trust it.

## Question answered

If I run the same build twice with the same inputs, how far apart do the timings and outputs land, and how often does a "win" or "regression" appear by chance?

## What stays the same as PR #15

Same committed harness (pinned SHA), same wheel (record SHA-256), same audio (`librispeech-60s.f32`) and model revisions, same dependencies, same thread settings (2-thread CI profile plus the deployment profile), same alternating pair order, and a fresh process per measurement with one warm-up and one timed run.

## What changes

| Item | A/B (PR #15) | A/A (this plan) |
|---|---|---|
| Side 1 / side 2 | fusion ON / fusion OFF | the same configuration, labelled `A1` / `A2`. Run it once with both sides ON and once with both OFF. |
| Expected speedup | unknown | exactly 1.00x |
| Expected transcripts | may differ | must be identical (WER 0) |

Implementation: the harness toggles sides through one environment variable (`CT2_CPU_FUSED_ATTENTION`). Add `--aa on|off` to the harness (or the wrapper). It sets that variable to the same value for both sides and keeps the A1/A2 labels and the alternating order. Everything else in the harness and wrapper is unchanged. Commit the change and use that SHA for every run.

## Protocol

1. Pick one wheel and one machine. Record the wheel SHA-256, harness SHA, CPU model, OS, load average, and power/thermal state.
2. Run the wrapper as in PR #15 step 4, with `--aa on` and then `--aa off`. Use the same `--inputs-dir` for both.
3. Use many more pairs than the A/B run. Four pairs cannot estimate noise. Use at least 12 pairs per model and compute type (`--runs 12`), and 20 where the time allows. Keep the alternating order A1/A2, A2/A1, ...
4. Cover the same matrix: medium and large-v3, `float32` and `int8_float32`, 60 s audio, beam 5, temperature 0.
5. Repeat the whole A/A on three occasions: back to back, after a reboot, and at a different time of day. This separates within-run noise from between-session drift.
6. Repeat on each machine from the PR matrix (M4 Pro, Ryzen AI Max+ 395, i9-9880H, EPYC 7B13, CI runners). The i9-9880H showed the largest spread, so run it first.

## Metrics

For each model and compute type:

- Per-pair ratio `r_i = A1_i / A2_i`, the median ratio, and its spread (min, max, IQR).
- Mean, standard deviation, and coefficient of variation (CV) of each side.
- Position bias: median of `A1/A2` over pairs where A1 ran first versus pairs where A2 ran first. A gap between the two means order effects such as thermal throttling or cache state.
- Drift: slope of latency against pair index, to expose thermal throttling or background load.
- Output agreement: exact text match and WER for every pair. Any mismatch inside an A/A run means the build is non-deterministic and A/B text differences cannot be attributed to the change.
- Bootstrap 95% confidence interval of the median ratio. Its width is the minimum detectable effect.
- False-positive rate: with the PR's decision rule (for example "speedup outside the observed spread counts as a win"), count how often A/A trips it. Simulate by resampling groups of 4 pairs (the PR's size) from the 12-20 pairs.

## Decision rules

- **Noise floor** per machine and configuration: the half-width of the 95% CI of the A/A median ratio, from the worst of the three sessions.
- An A/B result is trustworthy only if its speedup lies outside that floor, its direction matches in all repeated sessions, and the order-bias check passes.
- For any configuration whose A/A CV exceeds about 2%, or whose A/A false-positive rate exceeds 5%, treat A/B timings there as inconclusive until the machine is quieter, pinned, or has more pairs.
- If A/A transcripts ever differ, fix determinism first (thread count, GEMM backend, MKL conditional numerical reproducibility).

## Report

Per machine and configuration: wheel SHA-256, harness SHA, raw JSON, the table above (median ratio, 95% CI, CV, position bias, drift, text agreement), and the resulting noise floor. Then re-read the PR #15 results against these floors. For example, the 1-3% speedups on EPYC and the +/-5-8% swings on the i9-9880H are expected to fall inside the noise floor, and this plan tests that.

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
