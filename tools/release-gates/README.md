# Release gate

Compares candidate wheels with the latest PyPI release and blocks publication on
regressions. Tasks and thresholds are defined in `tasks.py` and `run_gate.py`.

| Task | CI workload | Failure threshold |
| --- | --- | --- |
| Whisper tiny | 20 LibriSpeech dummy clean samples | WER increase >0.01 (1 percentage point) |
| opus-mt-en-de | 500 WMT14 sentences | BLEU decrease >1 point |
| T5Gemma 2 270M | 20 SQuAD prompts, up to 64 output tokens | Throughput only |
| Gemma 3 270M | 20 SQuAD prompts, default generation length | Throughput only |
| All tasks | Median throughput | Confirmed drop >10% (macOS: and > baseline spread) |

T5Gemma and Gemma use pinned model/dataset revisions, seed 42, and at most 512 input tokens.
Invalid metrics and runtime errors fail immediately.

Each task tests `default`, then `auto`, skipping `auto` only if both modes resolve
identically on both wheels. Models are converted once per wheel and reused.

Measurements use three alternating baseline/candidate pairs in fresh processes,
with warm-up, two CPU threads, and one worker. A median throughput drop >10%
requires confirmation in 5 additional pairs. Quality failures remain blocking.

Two runner noise sources are handled where they occur (see #2209):

- On Linux x86-64, a T5Gemma process often runs a pass 10-20% slow and usually
  recovers in the next, so each T5Gemma measurement times two passes in the
  same process and reports their combined throughput, which dilutes a slow pass.
- On macOS, measurements drift by more than 10% in both directions, so a drop
  must also exceed the round's baseline spread, (max - min) / median of the
  baseline runs capped at 25%, in both the measurement and the confirmation round.

## Running

CI runs on tag pushes, pushes to `master`, manual dispatches, and PRs labeled
`release_gates`, using CPython 3.12 wheels:
Linux x86-64/ARM64 CPU, Windows x86-64 CPU, and macOS ARM64 CPU/MPS.
MPS requires Apple Silicon and MPS-enabled wheels.

```sh
python tools/release-gates/run_gate.py --candidate-wheel-pattern "dist/*.whl"
```

The pattern must match exactly one wheel; `--candidate-wheel` accepts a path or
pip spec. Omit both to compare PyPI against itself. Options:

- `--device cpu|cuda|mps` (default: `cpu`).
- `--limit N`: Whisper samples and T5Gemma prompts (default: 50; 0 uses all).
- `--bleu-limit N`: translation sentences (default: 500).

Direct translation task invocations through `tasks.py` require `--model-dir`.

## GPTQModel AWQ conversion quality

See the [AWQ test plan](awq-test-plan.md) for the checkpoint matrix, acceptance
criteria, and rollout.

Run the AWQ check manually on an NVIDIA GPU with compute capability 7.5 or
newer, using a CUDA-enabled CTranslate2 build of the branch under test. Install
GPTQModel and Transformers as described in the
[quantization guide](../../docs/quantization.md#4-bit-awq).

Run one check per checkpoint, packing layout, and group size. Supply separate
calibration and held-out evaluation files with one text sample per line.

```sh
python tools/release-gates/check_awq.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --calibration calibration.txt --evaluation heldout.txt \
  --format gemm --group-size 128 \
  --max-quantization-nll-increase 0.10 --max-ct2-token-nll-mae 0.05
```

To repeat conversion and scoring with an existing GPTQModel export of the same
source checkpoint, add `--awq-checkpoint /path/to/awq-export`.

The command scores the dense source, quantizes and saves it with GPTQModel,
converts the saved checkpoint with CT2, and reloads the same AWQ checkpoint in
GPTQModel as the reference. It reports:

* Mean next-token negative log-likelihood (NLL) for the dense, packed AWQ, and CT2
  models on the same held-out tokens.
* The increase in NLL from quantization and the mean absolute per-token NLL
  difference introduced by CT2 during prefill and cached decoding. The decode
  comparison scores the tokens CT2 actually generated under the same prefixes.

The command prints a JSON report and exits with a nonzero status on conversion,
runtime, or quality failures. The example limits are starting points. Set
thresholds for the checkpoint and evaluation corpus before using the result as
a release gate. Use `--revision` with a Hub commit and retain the report and
evaluation inputs for repeatable comparisons. Increase `--max-tokens` and use
long evaluation samples to cover a model's sliding-window boundary.

Start with a dense checkpoint for each CT2 AWQ loader you intend to qualify:
Llama, Mistral, Phi-3, Qwen2/2.5 text, dense Qwen3, and Gemma 3 text. Repeat for
GEMV where you intend to support it. Gemma 4 needs importer work before it can
pass this check. GPTQModel's architecture registry is broader than CT2's
converter and runtime support. A passing report qualifies the tested checkpoint,
layout, group size, and workload.
