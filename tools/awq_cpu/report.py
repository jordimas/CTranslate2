"""Summarize capped groups. A synchronous burst has one submission and return."""

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def summary(rows):
    ok = [r for r in rows if not r["error"]]
    batches = {r["offset"]: r for r in rows}
    seconds = sum(r["counted_s"] for r in batches.values())
    latencies = sorted(r["completion_s"] for r in ok)
    lengths = [r["length"] for r in ok]
    ttft = [r["ttft_s"] for r in rows if r["ttft_s"] and r["ttft_s"] <= r["counted_s"]]
    return {
        "completed": len(ok),
        "submitted": len(rows),
        "deadlines": sum(r["error"] == "deadline" for r in rows),
        "failed": sum(r["error"] not in ("deadline", None) for r in rows),
        "measured_s": seconds,
        "median_ttft_s": statistics.median(ttft) if ttft else None,
        "median_completion_s": statistics.median(latencies) if ok else None,
        "p95_completion_s": latencies[math.ceil(0.95 * len(ok)) - 1] if ok else None,
        "requests_s": len(ok) / seconds,
        "output_tokens_s": sum(lengths) / seconds,
        "median_length": statistics.median(lengths) if ok else None,
        "output_tokens": sum(lengths),
        "peak_rss_gib": max(r["peak_rss_kib"] for r in rows) / 2**20,
    }


def report(root):
    groups = defaultdict(list)
    prompts = {
        r["row"]: r
        for r in map(json.loads, (root / "prompts.jsonl").read_text().splitlines())
    }
    assert len(prompts) == 96
    for path in sorted(root.glob("*-*.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            model, fmt, size = r["model"], r["format"], r["size"]
            assert len(prompts[r["row"]]["ids"][model]) == r["input_length"]
            assert r["length"] == len(r["output_ids"]) <= 128
            for bucket in [r["bucket"], "all"]:
                groups[model, fmt, size, bucket].append(r)
    with (root / "summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "format",
                "batch",
                "min_input",
                *summary(next(iter(groups.values()))),
            ]
        )
        for key, rows in groups.items():
            values = summary(rows)
            assert values["measured_s"] <= (180 if key[-1] == "all" else 60) + 1e-5
            writer.writerow(
                [
                    *key,
                    *(
                        round(x, 4) if isinstance(x, float) else x
                        for x in values.values()
                    ),
                ]
            )
    # Compare only common, fully completed requests. Avoid length bias in
    # decode speed by excluding prefill and the first output token.
    with (root / "pairs.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "batch",
                "rows",
                "same_ids",
                "awq_ttft_s",
                "int8_ttft_s",
                "awq_decode_tok_s",
                "int8_decode_tok_s",
            ]
        )
        for model, fmt, size, bucket in groups:
            if fmt != "awq" or bucket != "all":
                continue
            a, b = [
                {
                    r["row"]: r
                    for r in groups.get((model, mode, size, bucket), [])
                    if not r["error"]
                }
                for mode in ("awq", "int8")
            ]
            common = sorted(a.keys() & b.keys())
            if not common:
                continue

            def rate(records, common=common):
                by_batch = {records[i]["offset"]: records[i] for i in common}
                dt = sum(r["completion_s"] - r["ttft_s"] for r in by_batch.values())
                return round(sum(records[i]["length"] - 1 for i in common) / dt, 3)

            writer.writerow(
                [
                    model,
                    size,
                    len(common),
                    sum(a[i]["output_ids"] == b[i]["output_ids"] for i in common),
                    *(
                        round(statistics.median(x[i]["ttft_s"] for i in common), 4)
                        for x in (a, b)
                    ),
                    rate(a),
                    rate(b),
                ]
            )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
