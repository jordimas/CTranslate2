"""Combine the per-platform CPU allocator benchmarks into the Actions comparison table."""

import argparse
from html import escape
import json
import os
from pathlib import Path

WORKLOADS = {
    "whisper_wer": "Whisper tiny",
    "opus_bleu": "Opus-MT",
    "t5gemma_generation": "T5Gemma",
    "gemma_generation": "Gemma 3",
}


def render(reports):
    # Key by the requested type and both effective types so different precisions
    # never appear as the same measurement on different runners.
    changes = {}
    for report in reports:
        for row in report["metrics"]:
            if row["metric"] not in ("tokens_per_sec", "rtf_inverse"):
                continue
            key = (row["task"], row["compute"], row["baseline_compute"],
                   row["candidate_compute"], row["phase"])
            base = row["baseline"]
            delta = f"{(row['candidate'] / base - 1) * 100:+.1f}%" if base else "n/a"
            changes.setdefault(key, {})[report["platform"]] = delta

    platforms = [report["platform"] for report in reports]
    lines = ["<h2>CPU allocator comparison</h2>",
             "<p>End-to-end throughput change relative to the baseline. Positive values mean faster "
             "inference. Initial results compare medians of three alternating pairs. A confirmation "
             "uses five further pairs. Each column covers a runner that produced measurements. A dash indicates a missing measurement.</p>",
             "<table><thead><tr><th scope=\"col\">Workload</th>"]
    lines.extend(f'<th scope="col">{escape(name)}</th>' for name in platforms)
    lines.append("</tr></thead><tbody>")

    def add_row(label, values):
        lines.append(f'<tr><th scope="row">{escape(label)}</th>'
                     + "".join(f"<td>{escape(value)}</td>" for value in values) + "</tr>")

    for side in ("baseline", "candidate"):
        add_row(f"{side.title()} allocator", [r["allocators"][side] for r in reports])
    add_row("Release gate", ["Passed" if r["passed"] else "Failed" for r in reports])
    for (task, requested, base_type, cand_type, phase), values in changes.items():
        precision = base_type if base_type == cand_type else f"{base_type} → {cand_type}"
        label = f"{WORKLOADS.get(task, task)} · {precision} ({requested})"
        if phase == "confirmation":
            label += " · confirmation"
        add_row(label, [values.get(name, "—") for name in platforms])
    lines.append("</tbody></table>")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the runner JSON files")
    directory = parser.parse_args().directory
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]
    if not reports:
        parser.error("no completed allocator benchmarks found")
    # Keep each OS together and x86 before ARM, matching the release-gate matrix.
    reports.sort(key=lambda r: (r["platform"].split()[0], "ARM" in r["platform"], r["platform"]))
    table = render(reports)
    document = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>CPU allocator comparison</title>'
                '<style>body{font:1rem system-ui;margin:2rem}table{border-collapse:collapse}'
                'td,th{border:1px solid #999;padding:.4rem .7rem}th{text-align:left}</style>\n'
                + table + "\n</html>\n")
    (directory / "results.html").write_text(document, encoding="utf-8")
    print(table)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as stream:
            print(table, file=stream)


if __name__ == "__main__":
    main()
