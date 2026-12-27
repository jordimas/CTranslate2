"""Write gptqmodel_test_plan_results.html from gptqmodel_test/results/*.json. Usage: results.py [cuda]  (default: the CPU results)"""
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

suffix = "_cuda" if sys.argv[1:] == ["cuda"] else ""
root = Path(__file__).resolve().parent / ("results" + suffix)
engines = [("hf", "Transformers, unquantized (FP32)"), ("gptqmodel", "GPTQModel AWQ"),
           ("ct2-awq", "CT2 AWQ (converted from GPTQModel)"), ("ct2-int8", "CT2 INT8 (int8_float32)")]
results = {e: json.loads(p.read_text()) for e, _ in engines if (p := root / f"{e}.json").exists()}

def row(cells, tag="td"):
    return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>\n"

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

rows = ""
for key, name in engines:
    r = results.get(key)
    rows += row([name] + ([f"{r['bleu']:.2f}", f"{r['tokens_per_second']:.1f}", r["tokens"], f"{r['seconds']:.0f}"]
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
device = "CUDA" if suffix else "CPU"
hardware = ("on a CUDA GPU" if suffix else
            "16 threads on an AMD Ryzen AI MAX+ PRO 395. Another process was using about three cores of the machine")
note = ("CT2 AWQ uses FP16 and a checkpoint with restored tensor names. CT2 INT8 uses int8_float16." if suffix else
        "CT2 AWQ uses the experimental oneDNN CPU path, with FP32 embeddings and output head and a checkpoint whose "
        "tensor names were restored after GPTQModel renamed them. CT2 INT8 quantizes the whole model.")
now = datetime.now(timezone.utc).strftime("%d %B %Y %H:%M UTC")
(root.parent / f"gptqmodel_test_plan_results{suffix}.html").write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GPTQModel test plan results</title>
<style>
body {{ margin: 3rem auto; max-width: 62rem; padding: 0 1rem; font: 1rem/1.55 system-ui, sans-serif; color: #182338; }}
table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
th, td {{ padding: .45rem .6rem; border-bottom: 1px solid #d7dfe9; text-align: left; vertical-align: top; }}
th {{ background: #edf2f7; }}
</style>
</head>
<body>
<h1>GPTQModel test plan results</h1>
<p>Last updated {now}. Plan: <code>gptqmodel_test_plan.md</code>.</p>
<h2>English to Catalan, Qwen3-0.6B, {device}</h2>
<p>First 200 sentences of FLORES-200 devtest, greedy decoding, at most 128 new tokens, one sentence at a time, {hardware}.
BLEU is sacrebleu corpus BLEU. Tokens per second counts generated
tokens over total generation time, including prompt processing.</p>
<table>
{row(["Engine", "BLEU", "Tokens/s", "Output tokens", "Time (s)"], "th")}{rows}</table>
<p>{note}</p>
<h2>Families supported by CT2 and GPTQModel</h2>
{family_tables()}<h2>Sample translations</h2>
{samples or "<p>No results yet.</p>"}
</body>
</html>
""")
