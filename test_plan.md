# Test plan: CPU fused attention

Check that the candidate speeds up Whisper medium and large-v3 without changing transcripts or slowing down the baseline. Test production wheels first. Use [the design and platform matrix](fused_attention.html) to see which configurations still need data.

## Use one committed harness

Always use the checked-in [benchmark script](tools/benchmark_encoder_fuse.py). Pin its commit separately from the baseline and candidate builds. Keep the same harness, dependencies, inputs, settings, and CPU allocation across both sides. If you change the harness, commit the change and rerun both sides. Use the same revision for later repeats.

## Production wheels (CI)

Manually run [CI](.github/workflows/ci.yml) with `cpu-attention-benchmark=true`. The committed [wheel runner](tools/release-gates/benchmark_cpu_attention.py) uses the shared harness to compare fusion on and off in the **same wheel**. It runs four alternating pairs per configuration: medium and large-v3 in `float32` and `int8_float32`, with 60 s of English LibriSpeech, two threads, beam 5, and temperature 0.

Download the `cpu-attention-<runner>` artifacts and record the run ID. For comparisons across runs, use `environment.json` to verify the commit, input and model revisions, and dependencies. Check that the benchmark job, wrapper, harness, and helpers are unchanged. These timings measure the effect of fusion in the candidate wheel; they do not compare it with PyPI or `master`.

## Shared protocol for every machine

1. **Download the wheel. Never build it locally.** Use only a CPython 3.12 wheel from [Actions run 46420723975](https://github.com/jordimas/CTranslate2/actions/runs/46420723975), built at `62a5991746ea78899691be3d2f0ef6614c32da8c`. On the run page, download the `python-wheels-*` artifact matching your OS and architecture. Choose the `cp312-cp312` wheel inside it and record its filename and SHA-256. If the matching artifact or wheel is unavailable, mark that configuration untested. This run provides candidate wheels only; the shared comparison is fusion on/off in that same wheel.
2. **Share the inputs once.** The coordinator prepares one bundle: `librispeech-60s.f32` and `environment.json` from a separate `cpu-attention-<runner>` artifact, the exact `medium` and `large-v3` model directories at the revisions recorded there, and a pinned `requirements-whisper.txt` that excludes CTranslate2. Record the input artifact's run ID, the full harness SHA, model revisions, and audio and model file SHA-256 hashes in the manifest. Verify the files against it. The harness commit is pinned independently of the wheel commit; use `2e4b31ec` (or its full SHA) for the alternating benchmark.
3. **Set up a clean environment.** In a new Python 3.12 environment, install the downloaded wheel with `python -m pip install --only-binary=:all: -r requirements-whisper.txt "path/to/downloaded.whl"` (replace the wheel path). Use the same Python patch release where available and record `python --version` and `python -m pip freeze`. From the repository, set `HARNESS_SHA` to the full SHA from the manifest and check out the harness once:

   ```sh
   git worktree add --detach ../ct2-benchmark-harness "$HARNESS_SHA"
   git -C ../ct2-benchmark-harness rev-parse HEAD
   ```

   In PowerShell, use `$env:HARNESS_SHA` if you set it as an environment variable. Run from the repository with the shared clip at `inputs/librispeech-60s.f32` and the model directories under `inputs/models/`.
4. **Match CI's CPU settings.** Run on an idle machine, one benchmark at a time, with no manual CPU affinity or overrides for CPU ISA or GEMM backend. Use a fresh shell and set these variables:

   POSIX shell (Linux/macOS):

   ```sh
   export CT2_VERBOSE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
   export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
   ```

   PowerShell (Windows):

   ```powershell
   $env:CT2_VERBOSE = '1'; $env:PYTHONUNBUFFERED = '1'; $env:PYTHONUTF8 = '1'
   $env:OMP_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'
   $env:OPENBLAS_NUM_THREADS = '2'; $env:VECLIB_MAXIMUM_THREADS = '2'
   ```

5. **Run the exact command below.** Activate the environment and verify `python -m pip show ctranslate2` points to it. The command works in POSIX shells and PowerShell.

   ```text
   python ../ct2-benchmark-harness/tools/benchmark_encoder_fuse.py --models medium large-v3 --compute-types int8_float32 float32 --models-dir inputs/models --audio inputs/librispeech-60s.f32 --duration 60 --language en --beam-size 5 --threads 2 --runs 4 --output candidate.json > candidate.log 2>&1
   ```

6. **Return `candidate.json`, `candidate.log`, and metadata.** Include the manifest, Python version and package list, wheel filename and hash, OS version, CPU model and architecture, and active GEMM and threading backends from the logs or build metadata. Flag any deviation so it can be grouped separately.

`--runs 4` means ON/OFF, OFF/ON, ON/OFF, OFF/ON for each model and compute type. Each measurement starts a fresh process with one warm-up and one timed run. Whisper uses temperature 0 with no sampling fallback. Candidate on/off isolates fusion. A separate comparison with `master` is needed to check for regressions against `master`.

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
