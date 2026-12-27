"""Write gptqmodel_test_plan_results.html from gptqmodel_test/results_{cuda,rocm,cpu}/*/*.json. Usage: results.py"""
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmark_cuda import supported_repos

ROOT = Path(__file__).resolve().parent
engine_keys = ("hf", "gptqmodel", "ct2-awq", "ct2-int8", "ct2-master-awq")

def read_results(directory):
    return {e: json.loads(p.read_text()) for e in engine_keys
            if (p := directory / f"{e}.json").is_file()}

def row(cells, tag="td", winners=()):
    attributes = ' class="winner" title="Best value"'
    return "<tr>" + "".join(
        f"<{tag}{attributes if index in winners else ''}>{cell}</{tag}>"
        for index, cell in enumerate(cells)
    ) + "</tr>\n"

def family_tables():
    """Render the family tables of the test plan (sections "A." and "B.") as HTML."""
    plan = (Path(__file__).resolve().parent / "gptqmodel_test_plan.md").read_text()
    out = ""
    for section in plan.split("\n## ")[1:]:
        title, *lines = section.split("\n")
        if not title.startswith(("A. ", "B. ")):
            continue
        cells = [[html.escape(c.strip()) for c in l.strip("|").split("|")]
                 for l in lines if l.startswith("|") and not l.startswith("|---")]
        out += f"<h3>{html.escape(title)}</h3>\n<div style=\"overflow-x: auto\">\n<table>\n"
        out += row(cells[0], "th") + "".join(row(c) for c in cells[1:]) + "</table>\n</div>\n"
    return out

def translation_table(device, columns):
    """One row per model; columns are (label, engine) pairs, INT8 first and AWQ second."""
    table = row(["Model"] + [f"{label} BLEU" for label, _ in columns]
                + [f"{label} tokens/s" for label, _ in columns], "th")
    empty_outputs = ""
    for repo in supported_repos():
        model = repo.rsplit("/", 1)[-1]
        model_results = read_results(ROOT / f"results_{device}" / model)
        ct2_results = [model_results.get(engine) for _, engine in columns]
        empty = [label for (label, _), result in zip(columns, ct2_results)
                 if result and result["hypotheses"] and not any(result["hypotheses"])]
        if empty:
            empty_outputs += (f"<p>{html.escape(model)} produced empty decoded text for every sentence "
                              f"with {', '.join(empty)}.</p>\n")
        metrics = [html.escape(model)]
        winners = []
        for field, decimals in (("bleu", 2), ("tokens_per_second", 1)):
            values = [(i, round(result[field], decimals)) for i, result in enumerate(ct2_results) if result]
            if len(values) > 1:
                best = max(value for _, value in values)
                winners.extend(len(metrics) + i for i, value in values if value == best)
            cells = [f"{result[field]:.{decimals}f}" if result else "—" for result in ct2_results]
            int8, awq = ct2_results[:2]
            if int8 and awq and int8[field] > 0:
                change = 100 * (awq[field] - int8[field]) / int8[field]
                cells[1] += f' <small class="change">({change:+.1f}%)</small>'
            metrics.extend(cells)
        table += row(metrics, winners=winners)
    return f"<table>\n{table}</table>\n", empty_outputs

def sample_tables(device, precision):
    engines = [("hf", f"Transformers, unquantized (FP{precision})"), ("gptqmodel", "GPTQModel AWQ"),
               ("ct2-awq", "CT2 AWQ (converted from GPTQModel)"), ("ct2-int8", f"CT2 INT8 (int8_float{precision})")]
    results = read_results(ROOT / f"results_{device}" / "Qwen3-0.6B")
    if not results:
        return "<p>No results yet.</p>\n"
    first = next(iter(results.values()))
    samples = ""
    for i in range(5):
        samples += f"<h4>Sentence {i + 1}</h4>\n<table>\n"
        samples += row(["English", html.escape(first["sources"][i])])
        samples += row(["Reference", html.escape(first["references"][i])])
        for key, name in engines:
            if key in results:
                samples += row([name, html.escape(results[key]["hypotheses"][i])])
        samples += "</table>\n"
    return samples

cuda_table, cuda_empty = translation_table(
    "cuda", [("CT2 INT8", "ct2-int8"), ("CT2 AWQ", "ct2-awq"), ("Master AWQ", "ct2-master-awq")])
rocm_table, rocm_empty = translation_table("rocm", [("CT2 INT8", "ct2-int8"), ("CT2 AWQ", "ct2-awq")])
cpu_table, cpu_empty = translation_table("cpu", [("CT2 INT8", "ct2-int8"), ("CT2 AWQ", "ct2-awq")])
now = datetime.now(timezone.utc).strftime("%d %B %Y %H:%M UTC")
(ROOT / "gptqmodel_test_plan_results.html").write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GPTQModel test plan results</title>
<style>
body {{ margin: 3rem auto; max-width: 62rem; padding: 0 1rem; font: 1rem/1.55 system-ui, sans-serif; color: #182338; }}
table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
th, td {{ padding: .45rem .6rem; border-bottom: 1px solid #d7dfe9; text-align: left; vertical-align: top; }}
th {{ background: #edf2f7; }}
.winner {{ background: #dce6df; color: #193527; font-weight: 700; }}
.change {{ display: block; font-size: .83em; font-weight: 400; }}
</style>
</head>
<body>
<h1>GPTQModel test plan results</h1>
<p>Last updated {now}. See the <a href="gptqmodel_test_plan.md">test plan</a> for the test setup and pass criteria.</p>
<p>All translation tables use the first 200 sentences of FLORES-200 devtest, greedy decoding, at most
128 new tokens, one sentence at a time. BLEU is sacrebleu corpus BLEU. Tokens per second counts generated
tokens over total generation time, including prompt processing. Percentages in the CT2 AWQ columns are
relative to INT8. A dash marks an unavailable result.</p>
<h2>English to Catalan, CUDA</h2>
{cuda_table}<p>Both AWQ runs use the same GEMM checkpoint with FP16 activations. CT2 INT8 uses int8_float16.</p>
{cuda_empty}<h2>English to Catalan, ROCm</h2>
{rocm_table}<p>AMD Radeon 8060S (gfx1151) integrated GPU. CT2 AWQ compiles the CUDA kernels with HIP: the NVIDIA tensor
core instructions are replaced by plain multiply-accumulate loops, without AMD matrix instructions. AWQ uses the
same quantized GEMM checkpoint as on CPU, with FP16 tensors. CT2 INT8 uses int8_float16. There is no master AWQ
column because master does not support AWQ on ROCm.</p>
{rocm_empty}<h2>English to Catalan, CPU</h2>
{cpu_table}<p>16 threads on an AMD Ryzen AI MAX+ PRO 395. CT2 AWQ used the experimental oneDNN CPU path,
now available on <code>feat/awq-cpu</code>, with FP32 embeddings and output head and a GEMM checkpoint whose
tensor names were restored after GPTQModel renamed them. CT2 INT8 uses int8_float32 and quantizes the whole model. There is no master AWQ
column because master has no CPU AWQ support.</p>
{cpu_empty}<h2>Families supported by CT2 and GPTQModel</h2>
<p>CUDA scores are KL divergence in nats per token against GPTQModel on the same checkpoint. The pass threshold is 0.05.</p>
{family_tables()}<h2>Qwen3-0.6B sample translations</h2>
<h3>CUDA</h3>
{sample_tables("cuda", 16)}<h3>ROCm</h3>
{sample_tables("rocm", 16)}<h3>CPU</h3>
{sample_tables("cpu", 32)}<h2>Open questions</h2>
<ul>
<li>Can CTranslate2 share AWQ conversion across model families? <code>ModelLoader.set_linear</code> already copies packed weights, scales, and zero points. A shared path could also validate AWQ metadata, while model loaders would continue to map tensor names and handle fused projections.</li>
</ul>
</body>
</html>
""")
