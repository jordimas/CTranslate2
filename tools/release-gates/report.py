"""Summarize A/A benchmark logs: one row per runner, one column per model.

Each cell is the mean +- standard deviation of the time per unit of work over every
measurement of that model (baseline and candidate run the same wheel in an A/A test):
milliseconds per audio second for Whisper and milliseconds per token for the others.
Only the `default` compute type is used so different precisions are not mixed.
The last column averages across models: each model's mean is divided by the fastest
runner's mean for that model, and the column shows the mean +- std of those ratios
(1.00 = fastest on every model), since the models use different units.

  python report.py DIR               # DIR holds one aa-<os>-<device>/aa-results.log per runner
  python report.py --run RUN_ID      # download the artifacts of a workflow run first
  python report.py --run RUN_ID --wait
"""

import argparse
import ast
import html
import json
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time

REPO = "jordimas/CTranslate2"
MEASURED = re.compile(r"\[gate\] (\w+): (?:baseline|candidate) measurements=(\[.*\])")
COMPUTE = re.compile(r"\[gate\] (\w+): compute_type=(\w+)")
MODELS = {
    "whisper_wer": "whisper tiny",
    "whisper_medium_wer": "whisper medium",
    "whisper_large_v3_wer": "whisper large-v3",
    "opus_bleu": "opus-mt-en-de",
    "gemma_generation": "gemma-3-270m",
}


def unit(task):
    return "ms/audio-s" if task.startswith("whisper") else "ms/token"


def parse(log, compute_type="default"):
    """Return {task: [ms per unit of work]} for one runner log."""
    times, current = {}, {}
    with open(log, errors="replace") as lines:
        for line in lines:
            if line.startswith("[gate] ") and (m := COMPUTE.match(line)):
                current[m[1]] = m[2]
            elif line.startswith("[gate] ") and (m := MEASURED.match(line)):
                task = m[1]
                if current.get(task) != compute_type:
                    continue
                for result in ast.literal_eval(m[2]):
                    rate = result.get("rtf_inverse", result.get("tokens_per_sec"))
                    times.setdefault(task, []).append(1000.0 / rate)
    return times


def collect(directory):
    rows = {}
    for log in sorted(pathlib.Path(directory).glob("aa-*/aa-results.log")):
        os_name, _, device = log.parent.name[3:].rpartition("-")
        rows[f"{os_name} ({device})"] = parse(log)
    return rows


def machines(directory):
    """Return {runner: machine info dict} from each runner's machine.json."""
    out = {}
    for path in sorted(pathlib.Path(directory).glob("aa-*/machine.json")):
        os_name, _, device = path.parent.name[3:].rpartition("-")
        try:
            out[f"{os_name} ({device})"] = json.loads(path.read_text())
        except ValueError:
            pass
    return out


MACHINE_COLUMNS = [("CPU", "cpu"), ("cores", "cores"), ("RAM (GB)", "ram_gb"), ("OS", "os"),
                   ("arch", "arch"), ("GPU", "gpu"), ("Python", "python"),
                   ("runner type", "environment"), ("load at start", "load_avg")]


def machine_table(rows, info):
    header = ["runner"] + [title for title, _ in MACHINE_COLUMNS]
    body = [[name] + [str(info.get(name, {}).get(key) or "-") for _, key in MACHINE_COLUMNS]
            for name in rows]
    return header, body


def cell(values):
    if not values:
        return "-"
    return f"{statistics.mean(values):.2f} ± {statistics.pstdev(values):.2f}"


def relative(rows, tasks):
    """Per runner: mean +- std of (model mean / fastest runner's mean for that model)."""
    fastest = {t: min(statistics.mean(r[t]) for r in rows.values() if t in r) for t in tasks}
    out = {}
    for name, r in rows.items():
        ratios = [statistics.mean(r[t]) / fastest[t] for t in tasks if t in r]
        out[name] = (f"{statistics.mean(ratios):.2f} ± {statistics.pstdev(ratios):.2f}"
                     if ratios else "-")
    return out


def table(rows):
    tasks = [t for t in MODELS if any(t in r for r in rows.values())]
    rel = relative(rows, tasks)
    header = (["runner"] + [f"{MODELS[t]} ({unit(t)})" for t in tasks]
              + ["average across models (x fastest)"])
    body = [[name] + [cell(r.get(t)) for t in tasks] + [rel[name]] for name, r in rows.items()]
    return header, body


def to_text(header, body):
    widths = [max(len(r[i]) for r in [header] + body) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w) for c, w in zip(r, widths))
    return "\n".join([line(header), "  ".join("-" * w for w in widths)] + [line(r) for r in body])


def html_table(header, body):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>"
                   for r in body)
    return f"<table><tr>{head}</tr>{rows}</table>"


def to_html(header, body, title, machine=None):
    return (f"<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title>"
            "<style>body{font:14px sans-serif;margin:2em}table{border-collapse:collapse}"
            "td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}"
            "td:first-child,th:first-child{text-align:left}th{background:#f4f4f4}</style>"
            f"<h1>{html.escape(title)}</h1>{html_table(header, body)}"
            "<p>Mean ± standard deviation of the time per unit of work over all baseline "
            "and candidate measurements (same wheel on both sides), default compute type. The last "
            "column is the mean ± std across models of each runner's time divided by the fastest "
            "runner's time for that model.</p>"
            + ("<h2>Runners</h2>" + html_table(*machine) if machine else ""))


def gh(*args):
    return subprocess.run(["gh", *args, "--repo", REPO], check=True,
                          capture_output=True, text=True).stdout.strip()


def wait_for(run_id):
    while gh("run", "view", run_id, "--json", "status", "--jq", ".status") != "completed":
        time.sleep(240)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("directory", nargs="?", help="directory of downloaded aa-* artifacts")
    p.add_argument("--run", help="workflow run ID whose artifacts are downloaded")
    p.add_argument("--wait", action="store_true", help="wait for --run to complete first")
    p.add_argument("--output", default="benchmark-report.html")
    args = p.parse_args()
    if bool(args.directory) == bool(args.run):
        p.error("give either DIR or --run RUN_ID")
    directory = args.directory
    title = "A/A benchmark" + (f" (run {args.run})" if args.run else "")
    with tempfile.TemporaryDirectory() as tmp:
        if args.run:
            if args.wait:
                wait_for(args.run)
            directory = tmp
            subprocess.run(["gh", "run", "download", args.run, "--repo", REPO, "-D", tmp],
                           check=True)
        rows = collect(directory)
        if not rows:
            sys.exit(f"no aa-*/aa-results.log found in {directory}")
        header, body = table(rows)
        machine = machine_table(rows, machines(directory))
        print(to_text(header, body))
        print("\n" + to_text(*machine))
        pathlib.Path(args.output).write_text(to_html(header, body, title, machine),
                                             encoding="utf-8")
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
