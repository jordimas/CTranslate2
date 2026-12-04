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
