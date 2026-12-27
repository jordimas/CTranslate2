"""Replay one CPU checkpoint. Use one process per checkpoint for peak RSS."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter as now

import ctranslate2 as ct2


def measure(engine, tokens, options, remaining):
    size = len(tokens)
    first = [None] * size
    partial = [[] for _ in tokens]

    def callback(step):
        t = now()
        i = step.batch_id
        if first[i] is None:
            first[i] = t - start
        partial[i].append(step.token_id)
        return t >= deadline

    start = now()
    deadline = start + remaining
    error = None
    try:
        results = engine.generate_batch(
            tokens, max_length=128, callback=callback, **options
        )
        end = now()
        outputs = [x.sequences_ids[0] for x in results]
        if end > deadline:
            error = "deadline"
    except (RuntimeError, MemoryError) as e:
        end = now()
        outputs = partial
        error = str(e) or type(e).__name__
    return first, outputs, error, end - start


def run(args):
    rows = list(map(json.loads, args.prompts.read_text().splitlines()))
    assert len(rows) == 96
    stop = [128001, 128008, 128009] if args.model == "llama" else [151645, 151643]
    mode = "int8_float32" if args.format == "int8" else "float32"
    engine = ct2.Generator(
        str(args.folder),
        device="cpu",
        compute_type=mode,
        inter_threads=1,
        intra_threads=args.threads,
    )
    print(engine.device, engine.compute_type, file=sys.stderr)
    options = {
        "beam_size": 1,
        "sampling_topk": 1,
        "end_token": stop,
        "return_end_token": True,
        "include_prompt_in_result": False,
        "cache_static_prompt": False,
    }
    inputs = {r["row"]: list(map(str, r["ids"][args.model])) for r in rows}
    sample = inputs[rows[0]["row"]]
    smoke = engine.generate_batch([sample], max_length=8, **options)[0].sequences_ids[0]
    assert smoke and len(smoke) <= 8
    print("smoke", smoke, file=sys.stderr)
    if args.smoke:
        return
    for size in [1, 8]:
        engine.generate_batch([sample] * size, max_length=4, **options)
        # Maintain a separate elapsed budget per length bin while preserving
        # the shared shuffled order across bins.
        elapsed = {16: 0.0, 129: 0.0, 512: 0.0}
        for offset in range(0, len(rows), size):
            batch = rows[offset : offset + size]
            bucket = batch[0]["bucket"]
            remaining = args.seconds - elapsed[bucket]
            if remaining <= 0:
                continue
            tokens = [inputs[r["row"]] for r in batch]
            first, outputs, error, wall = measure(engine, tokens, options, remaining)
            duration = min(wall, remaining)
            elapsed[bucket] += duration
            for i, r in enumerate(batch):
                ids = outputs[i]
                if not error:
                    assert ids and (len(ids) == 128 or ids[-1] in stop)
                    assert first[i] is not None
                print(
                    json.dumps(
                        {
                            "model": args.model,
                            "format": args.format,
                            "size": size,
                            "bucket": bucket,
                            "offset": offset,
                            "row": r["row"],
                            "input_length": len(tokens[i]),
                            "ttft_s": first[i],
                            "completion_s": wall,
                            "counted_s": duration,
                            "output_ids": ids,
                            "length": len(ids),
                            "error": error,
                            "peak_rss_kib": resource.getrusage(
                                resource.RUSAGE_SELF
                            ).ru_maxrss,
                        }
                    ),
                    flush=True,
                )
            if error and error != "deadline":
                print(error, file=sys.stderr)
                elapsed[bucket] = args.seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("model", choices=["qwen3", "llama", "qwen2"])
    parser.add_argument("format", choices=["awq", "int8"])
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
