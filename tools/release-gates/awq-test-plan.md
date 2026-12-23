# GPTQModel AWQ conversion test plan

Qualify the complete path from a dense Hugging Face checkpoint through
GPTQModel's 4-bit AWQ export to CTranslate2 inference on CUDA. Record support
per checkpoint revision, packing layout, group size, and hardware. Use
[GPTQModel's model registry](https://github.com/ModelCloud/GPTQModel/blob/main/docs/supported-models.md)
as the inventory and track CT2's converter and runtime coverage for each entry.

The [quality runner](check_awq.py) already checks conversion and measures prefill
and cached-decode agreement one sample at a time. The checks below extend
coverage to packed tensors, batching, long contexts, and release qualification.
A float32 CPU fixture verified scoring and decode alignment. Synthetic
metrics verified pass/fail handling. See the [first execution
results](awq-test-results.md) for the importer defects and the Tesla T4 pilot
results.

## Release scope and current evidence

Use PR #37 to qualify **4-bit GEMM/128 on CUDA for named checkpoints and
workloads**. Track legacy checkpoint import and fresh GPTQModel export as
independent claims. Keep GEMV and Gemma 4 packed checkpoints in the test
matrix until their blockers are resolved.

| Case | Evidence collected on the T4 | Next pass required |
| --- | --- | --- |
| TinyLlama 1.1B GEMM/128 | Fresh export met all three smoke budgets. The outer shell returned 127 after the report was written. Legacy import and packed-reference parity passed. | Repeat from a fresh process with a frozen run script. Require zero exit and passing JSON, then run the larger qualification corpus. |
| Qwen2.5-0.5B and Qwen3-0.6B GEMM/128 | CT2 prefill and cached-decode parity passed. Both exports exceeded the 0.10 nats/token quantization budget. More Qwen2.5 calibration samples did not clear the budget. | Compare calibration recipes on a tuning split. Freeze the selected recipe and run a separate qualification split with the original thresholds. |
| Legacy Mistral and Phi-3 GEMM/128 | Fresh CT2 build passed import, prefill, batching, and cached decode. Both passed packed-reference token scoring. | Extend packed-reference scoring to the release corpus. Track fresh export separately. |
| Fresh Mistral and Phi-3 GEMM/128 | Mistral hit a T4 memory limit, then the CPU-staged retry reached the time limit. GPTQModel 7.6.0 stopped Phi-3 packing with `KeyError: 'q_zeros'`. | Give Mistral a larger-memory runner or a validated offload recipe. Reproduce Phi-3 with a pinned exporter and verify its fused projections before rerunning CT2 parity. |
| Gemma 3 text | The existing Gemma 3 1B GEMM/128 checkpoint passed CT2 parity. The dense 270M FP16 source emitted non-finite logits. | Establish a finite reference and a compatible runtime dtype for fresh export. Test both local and global attention. |
| GEMV/64 and GEMV/128 | Fresh-build synthetic fixtures produced non-finite logits. The legacy GEMV checkpoint failed during Transformers quantized layer selection. | Verify CT2 kernel parity and exporter compatibility independently, then run a real checkpoint through both. |
| Gemma 4 AWQ | Dense regression tests passed. The published 12B AWQ checkpoint reproduced the metadata error, and synthetic fixtures reproduced the Q/K rotary errors. | Verify metadata and packed Q/K permutation fixes with fixtures, then run 12B and 31B text cases on suitable hardware. |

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

Use one row per `(checkpoint revision, layout, group size, dtype, CUDA capability)`.
Track export, import, prefill, cached decode, and quantization quality
individually. For legacy checkpoints, record conversion parity. Mark the
dense-to-AWQ quality comparison **not applicable** when the exact dense
checkpoint or its tokenizer is unavailable.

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

Prioritize these regression fixtures before expanding published coverage.

| Case | Fixture and assertion |
| --- | --- |
| Conflicting layout declarations | Start from a real GEMM checkpoint, set `config.json` to GEMV_FAST, and retain the GEMM sidecar. Require a diagnostic identifying the conflict and no serialized model. |
| Invalid or incomplete weights | Cover group size zero, incompatible group and tensor dimensions, missing zero points, and missing scales. Exercise both the public CLI and direct loader. Check that failed forced conversion preserves a previously valid output. |
| Legacy and current metadata | Test legacy `version` and current `format` for each layout. Require the expected CT2 quantization type and identical packed tensors. |
| Q/K/V fusion | Use different query and KV widths and projections with all, some, or zero biases. Compare the fused bias vector, packed weights, scales, and zero points with the reference for both layouts. |
| GEMV CUDA | Test groups 64 and 128 at widths 256 and 1,024. Compare integer codes against an independent unpacker and GPU projection results against FP32 dequantization. Require finite values and parity for single-token and multi-token inputs before testing a full decoder. |
| Gemma 4 packed rotary | Test top-level and text-config metadata. Include a full-attention layer with K reused for V and a sliding-attention layer. Compare the exact Q/K code and zero-point mapping, scales, and normalization channels before comparing GPU logits. |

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
| Reliability and performance | Candidate versus the last qualified CT2 build and a native INT8 artifact converted from the same dense revision | On the same GPU, record conversion time, peak host/GPU memory, artifact size, warm first-token latency, decode time per token, and full-request latency. Use identical token IDs, batch sizes, and output lengths. See the [T4 INT8 baseline](awq-test-results.md#qwen25-gemm128-awq-versus-native-int8-on-cuda) for the batch-one pilot. |

Use the runner's documented starting limits of **0.10 nats/token** for the
quantization NLL increase and **0.05 nats/token** for the CT2 mean absolute
per-token NLL error, independently for prefill and decode. Treat these as pilot
values. Establish release thresholds from repeated runs on the pinned workloads,
then freeze the thresholds before evaluating candidate builds. Any non-finite
target score, invalid output, or runtime error fails the case.

For Qwen quantization quality, keep the 128- and 384-sample exports as
baselines. Tune candidate recipes on data representative of the intended
prompts, languages, and sequence lengths. Compare the frozen recipe on a
separate qualification corpus and retain the historical failures. Importer
parity remains measurable against the same saved export when its quality
compared with the dense source fails.

For CUDA parity, cover batch sizes 1 and 2+, both GEMM dispatch paths, normal
EOS stopping, and fixed-budget decode. Include a mixed batch with 32- and
1,024-token inputs, plus prompts just below, at, and above a real sliding
window. Run teacher-forced scoring and cached generation. Record maximum input
length and decode steps for each result.

Run the smoke case on the primary CUDA CI or release runner. Before advertising
a wider hardware range, repeat a representative case for each claimed layout on
the oldest claimed CUDA compute capability and a current GPU. Keep CUDA/driver
and dependency versions in each report.

## 4. Roll out and publish evidence

| Lane | Work to run | Publication criterion |
| --- | --- | --- |
| Every importer PR | Packing, metadata, and rejection fixtures on CPU. Run the release-gate utilities and relevant native and Python regressions. Compare any failure suspected to predate the PR against its base on the same runtime and hardware. | Importer fixtures pass. Each skipped or baseline-failing regression has recorded evidence. |
| CUDA smoke | Build from the branch under test. Convert a pinned AWQ artifact, reload in a fresh process, and compare prefill, mixed batches, and cached decode with a packed reference. Start with GEMM on the T4. Add GEMV after its layout-specific fixtures pass. | Zero exit and a valid passing report for each advertised smoke case. |
| Fresh export | Run the [quality command](README.md#gptqmodel-awq-conversion-quality) from a clean environment with pinned inputs. Preserve the saved export for parity retries so importer fixes are measured against identical weights. | Record both quality outcomes independently. An end-to-end quality claim requires both to pass. |
| Release candidate | Run the scoped matrix against the candidate wheel on the oldest claimed CUDA capability and a current GPU. Compare warmed prefill and decode throughput, peak RAM and VRAM, and artifact size with a qualified baseline on the same GPU. Repeat flagged performance measurements. | Publish the tested checkpoints and configurations. Record resource limits, unavailable hardware, and missing performance baselines for each affected claim. |

Attach the CT2 commit and wheel identity, checkpoint and tokenizer revisions,
checkpoint size and any access requirements, artifact and dataset hashes,
exact commands and exit statuses, dependency versions, GPU and driver, and
per-case JSON and logs. Record export, conversion, and inference durations
separately. Track OOMs, timeouts, exporter failures, and CT2 failures at the
stage where each occurred.

The immediate sequence is the TinyLlama rerun, importer validation fixes, and
the scoped GEMM release decision. GEMV and Gemma 4 each have their own
qualification path. Budget a same-day rerun for TinyLlama when the CUDA runner
and cached weights are available. Set broader dates after the first passing
GEMV and Gemma 4 projection fixtures and after securing the larger-memory and
additional CUDA runners.
