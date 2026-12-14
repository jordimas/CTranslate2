"""Time Whisper int8 encode/generate with the installed ctranslate2 wheel.

Uses random log-mel features and a fixed prompt, so no tokenizer or audio is needed: the
work per call is the same for every wheel. Prints one JSON line with median seconds.
"""
import argparse
import json
import statistics
import time

import ctranslate2
import numpy as np

# <|startoftranscript|>, <|en|>, <|transcribe|>, <|notimestamps|> in the multilingual vocabulary.
PROMPT = [50258, 50259, 50359, 50363]


def median_time(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--label", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--iters", type=int, default=7)
    parser.add_argument("--max_length", type=int, default=64)
    args = parser.parse_args()

    model = ctranslate2.models.Whisper(
        args.model, compute_type="int8", intra_threads=args.threads
    )
    rng = np.random.default_rng(0)
    n_mels = model.n_mels if hasattr(model, "n_mels") else 80
    features = ctranslate2.StorageView.from_array(
        rng.standard_normal((1, n_mels, 3000)).astype(np.float32)
    )

    encode = median_time(lambda: model.encode(features), args.iters, 2)
    encoded = model.encode(features)
    generate = median_time(
        lambda: model.generate(
            encoded, [PROMPT], max_length=args.max_length, beam_size=1, suppress_blank=False
        ),
        args.iters,
        2,
    )
    print(
        json.dumps(
            {
                "label": args.label,
                "ctranslate2": ctranslate2.__version__,
                "encode_s": round(encode, 4),
                "generate_s": round(generate, 4),
            }
        )
    )


if __name__ == "__main__":
    main()
