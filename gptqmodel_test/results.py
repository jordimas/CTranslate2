"""Write gptqmodel_test_plan_results.html from gptqmodel_test/results/*.json. Usage: results.py [cuda]  (default: the CPU results)"""
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmark_cuda import supported_repos

suffix = "_cuda" if sys.argv[1:] == ["cuda"] else ""
root = Path(__file__).resolve().parent / ("results" + suffix)
precision = 16 if suffix else 32
engines = [("hf", f"Transformers, unquantized (FP{precision})"), ("gptqmodel", "GPTQModel AWQ"),
           ("ct2-awq", "CT2 AWQ (converted from GPTQModel)"), ("ct2-int8", f"CT2 INT8 (int8_float{precision})")]
def read_results(directory):
    keys = [e for e, _ in engines] + ["ct2-master-awq"]
    return {e: json.loads(p.read_text()) for e in keys
            if (p := directory / f"{e}.json").is_file()}


results = read_results(root / "Qwen3-0.6B" if suffix else root)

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
        if suffix and "gemm CPU" in cells[0]:
            cpu_column = cells[0].index("gemm CPU")
            for values in cells:
                del values[cpu_column]
        out += f"<h3>{html.escape(title)}</h3>\n<div style=\"overflow-x: auto\">\n<table>\n"
        out += row(cells[0], "th") + "".join(row(c) for c in cells[1:]) + "</table>\n</div>\n"
    return out

empty_outputs = []
if suffix:
    table = row(["Model", "CT2 INT8 BLEU", "CT2 AWQ BLEU", "Master AWQ BLEU",
                 "CT2 INT8 tokens/s", "CT2 AWQ tokens/s", "Master AWQ tokens/s"], "th")
    for repo in supported_repos():
        model = repo.rsplit("/", 1)[-1]
        model_results = read_results(root / model)
        ct2_results = [model_results.get(engine)
                       for engine in ("ct2-int8", "ct2-awq", "ct2-master-awq")]
        labels = ("CT2 INT8", "CT2 AWQ", "master AWQ")
        empty = [label for label, result in zip(labels, ct2_results)
                 if result and result["hypotheses"] and not any(result["hypotheses"])]
        if empty:
            empty_outputs.append(
                f"<p>{html.escape(model)} produced empty decoded text for every sentence "
                f"with {', '.join(empty)}.</p>\n"
            )
        metrics = [html.escape(model)]
        winners = []
        for field, decimals in (("bleu", 2), ("tokens_per_second", 1)):
            values = [(i, round(result[field], decimals)) for i, result in enumerate(ct2_results) if result]
            if len(values) > 1:
                best = max(value for _, value in values)
                winners.extend(len(metrics) + i for i, value in values if value == best)
            cells = [f"{result[field]:.{decimals}f}" if result else "—" for result in ct2_results]
            int8, awq, _ = ct2_results
            if int8 and awq and int8[field] > 0:
                change = 100 * (awq[field] - int8[field]) / int8[field]
                cells[1] += f' <small class="change">({change:+.1f}%)</small>'
            metrics.extend(cells)
        table += row(metrics, winners=winners)
else:
    table = row(["Engine", "BLEU", "Tokens/s", "Output tokens", "Time (s)"], "th")
    for key, name in engines:
        r = results.get(key)
        table += row([name] + ([f"{r['bleu']:.2f}", f"{r['tokens_per_second']:.1f}", r["tokens"], f"{r['seconds']:.0f}"]
                               if r else ["pending"] * 4))
samples = ""
if results:
    first = next(iter(results.values()))
    for i in range(5):
        samples += f"<h3>Sentence {i + 1}</h3>\n<table>\n"
        samples += row(["English", html.escape(first["sources"][i])])
        samples += row(["Reference", html.escape(first["references"][i])])
        for key, name in engines:
            if key in results:
                samples += row([name, html.escape(results[key]["hypotheses"][i])])
        samples += "</table>\n"
translation_title = "English to Catalan, CUDA" if suffix else "English to Catalan, Qwen3-0.6B, CPU"
sample_title = "Qwen3-0.6B sample translations" if suffix else "Sample translations"
hardware = ("on a CUDA GPU" if suffix else
            "16 threads on an AMD Ryzen AI MAX+ PRO 395. Another process was using about three cores of the machine")
note = ("Both AWQ runs use the same GEMM checkpoint with FP16 activations. "
        "CT2 INT8 uses int8_float16. Percentages in the CT2 AWQ columns are relative to INT8. "
        "A dash marks an unavailable result." if suffix else
        "CT2 AWQ uses the experimental oneDNN CPU path, with FP32 embeddings and output head and a checkpoint whose "
        "tensor names were restored after GPTQModel renamed them. CT2 INT8 quantizes the whole model.")
now = datetime.now(timezone.utc).strftime("%d %B %Y %H:%M UTC")
(root.parent / "gptqmodel_test_plan_results.html").write_text(f"""<!doctype html>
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
<h2>{translation_title}</h2>
<p>First 200 sentences of FLORES-200 devtest, greedy decoding, at most 128 new tokens, one sentence at a time, {hardware}.
BLEU is sacrebleu corpus BLEU. Tokens per second counts generated
tokens over total generation time, including prompt processing.</p>
<table>
{table}</table>
<p>{note}</p>
{''.join(empty_outputs)}<h2>Families supported by CT2 and GPTQModel</h2>
<p>CUDA scores are KL divergence in nats per token against GPTQModel on the same checkpoint. The pass threshold is 0.05.</p>
{family_tables()}<h2>{sample_title}</h2>
{samples or "<p>No results yet.</p>"}
<h2>Open questions</h2>
<ul>
<li>Can CTranslate2 share AWQ conversion across model families? <code>ModelLoader.set_linear</code> already copies packed weights, scales, and zero points. A shared path could also validate AWQ metadata, while model loaders would continue to map tensor names and handle fused projections.</li>
</ul>
</body>
</html>
""")
