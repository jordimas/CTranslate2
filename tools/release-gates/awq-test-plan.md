# GPTQModel AWQ conversion test plan

Qualify the complete path from a dense Hugging Face checkpoint through
GPTQModel's 4-bit AWQ export to CTranslate2 inference on CUDA. Record support
per checkpoint revision, packing layout, group size, and hardware. Use
[GPTQModel's model registry](https://github.com/ModelCloud/GPTQModel/blob/main/docs/supported-models.md)
as the inventory and track CT2's converter and runtime coverage for each entry.

The [quality runner](check_awq.py) already checks conversion and measures prefill
and cached-decode agreement one sample at a time. The checks below extend
coverage to packed tensors, batching, long contexts, and release qualification.
CUDA qualification is pending. A float32 CPU fixture verified scoring and
decode alignment. Synthetic metrics verified pass/fail handling.
See the [first execution results](awq-test-results.md) for the importer defects
and the CUDA preflight outcome.

## 1. Build the checkpoint matrix

Use the checkpoint's Transformers `model_type` and CT2 loader as the unit of
architecture coverage. Split a family into additional rows when a variant
changes the attention layout, quantized projections, vocabulary handling, or
modalities. Pin the exact checkpoint revision for each test case.

| Priority | Candidate | Coverage to qualify |
| --- | --- | --- |
| Smoke | Qwen2.5-0.5B-Instruct | Documented workflow, GEMM, group size 128 |
| Loader coverage | Llama, Mistral, Phi-3, Qwen2 text, dense Qwen3 | One small published checkpoint per CT2 AWQ loader. Start with GEMM 128 and add GEMV 64 and 128 where the exporter and CT2 kernels accept the dimensions. |
| Loader coverage | Gemma 3 text | GEMM 128, then eligible GEMV cases. Exercise alternating attention, rotary handling, and vocabulary mapping. |
| Importer work | Gemma 4 12B and 31B text decoding | After fixing metadata and packed Q/K permutation, cover the distinct configurations, heterogeneous head sizes, shared K/V projection weights, and sliding and global attention. |
| Compatibility | Existing AutoAWQ GEMM and GEMV fixtures | Import through the public converter and run inference. Compare with a pinned packed reference. |
| CT2 implementation required | Prequantized Qwen3.5/3.8, Gemma 4 variants that require KV sharing, and other upstream architectures with missing CT2 capabilities | Record the first missing capability. Promote each architecture only after its converter and runtime cases pass. |

For each upstream registry entry, record its representative checkpoint,
architecture variant, requested layouts, status, and evidence. Use the statuses
**untested**, **pass**, **fail**, **blocked by exporter**, **blocked by CT2**, and
**blocked by environment**. Track a failure at the earliest stage that explains
it. A text-only pass applies to text decoding for that checkpoint.

## 2. Verify packing, conversion, and checkpoint compatibility

1. **Check packing with small deterministic fixtures.** Use known INT4 values,
   distinct scales and zero points, and multiple groups. Compare exported and
   imported tensors with an independent unpack/dequantize reference. Require
   exact integer-code and zero-point agreement after accounting for packing order,
   transposes, padding, and any intentional channel permutation. Compare scales
   at their stored precision. Cover both layouts, grouped-query Q/K/V fusion,
   and dense layers intentionally left unquantized.
2. **Check Gemma 4 at the projection level.** For each layout, compare Q and K
   against an unpacked rotary-permutation reference. Verify the matching Q/K
   normalization channels and compare V with its reference projection,
   including the case where the source model reuses K for V. Then check both
   attention types with a real checkpoint.
3. **Exercise the public interface.** Quantize with the documented GPTQModel
   recipe, save the checkpoint and tokenizer, and run
   `ct2-transformers-converter` without `--quantization`. Check that the CT2
   artifact retains the AWQ method and expected layout, then reload it in a
   fresh process. Compare tokenizer IDs, vocabulary size and order, BOS/EOS,
   and chat-template behavior on representative inputs.
4. **Exercise rejection paths.** Use fixtures with missing or inconsistent AWQ
   metadata, invalid group sizes or tensor dimensions, missing tensors, and
   unsupported layouts such as `compressed-tensors` and GEMV_FAST. Include
   unsupported architectures and device combinations. Require a clear failure,
   a nonzero CLI exit, and an output that cannot be mistaken for a usable model.

## 3. Measure quality and CUDA execution

For the smoke run, start with 128 representative calibration samples and at
least 2,000 held-out target tokens. For qualification, aim for at least 10,000
held-out target tokens, with enough examples per workload to review outliers.
Use disjoint data and retain corpus hashes. Include short prompts, representative
chat turns, multilingual text when applicable, and length buckets around each
model's sliding-window boundary. Apply the same template and token IDs in all
three runtimes.

| Test | Comparison | Pass criteria |
| --- | --- | --- |
| Quantization quality | Dense source versus the saved AWQ model reloaded in GPTQModel | Mean next-token negative log-likelihood (NLL) stays within a predeclared checkpoint budget. Record absolute NLL, perplexity ratio, and results by workload. |
| Conversion parity | Reloaded AWQ versus CT2 on identical token IDs | Prefill and cached decode independently meet their per-token NLL error budgets. Add p99 error and token agreement on positions with a clear reference top-1 margin so averages cannot hide isolated failures. |
| Cached decoding | CT2-generated tokens scored by the AWQ reference under the same prefixes | Check initial and later steps, the sliding-window boundary, and a separate case with normal EOS stopping. |
| Batching and dispatch | Batch size one versus mixed-length batches of two or more | Check per-sequence results across padding and batch reorder. Verify coverage of both the small-input GEMM kernel and the dequantize-then-GEMM path, plus the intended GEMV kernels. |
| Reliability and performance | Candidate versus the last qualified CT2 build on the same GPU | Record conversion time, peak host/GPU memory, artifact size, prefill throughput, and decode throughput. Repeat regressions under identical hardware and software settings. |

Use the runner's documented starting limits of **0.10 nats/token** for the
quantization NLL increase and **0.05 nats/token** for the CT2 mean absolute
per-token NLL error, independently for prefill and decode. Treat these as pilot
values. Establish release thresholds from repeated runs on the pinned workloads,
then freeze the thresholds before evaluating candidate builds. Any non-finite
target score, invalid output, or runtime error fails the case.

Run the smoke case on the primary CUDA CI or release runner. Before advertising
a wider hardware range, repeat a representative case for each claimed layout on
the oldest claimed CUDA compute capability and a current GPU. Keep CUDA/driver
and dependency versions in each report.

## 4. Roll out and publish evidence

1. **First CUDA pilot.** Run the documented Qwen2.5 GEMM recipe from a clean
   environment. Save the source revision, exact dependency versions, wheel
   identity, GPU and driver, corpus hashes, command, JSON report, and logs.
2. **Regression coverage.** Add packing and rejection fixtures to PR checks.
   Keep a pinned AWQ artifact for a fast CUDA import check. Run fresh
   quantization plus import in a scheduled or manual CUDA lane so exporter
   regressions can be detected independently of importer regressions.
3. **Release qualification.** Run the checkpoint matrix against the candidate
   wheel. Repeat failed performance measurements and investigate correctness
   failures at the exporter, importer, prefill, or decode step. Keep checkpoint
   sizes and any required access permissions with the matrix so blocked runs
   are visible.
4. **Support documentation.** Publish the passing rows and known gaps with the
   tested layouts and constraints. Add GPTQModel architectures to CT2 coverage
   as their implementation and test cases are completed.
