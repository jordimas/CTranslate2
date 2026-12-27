"""Prepare a common Dolly sample using the pinned checkpoint chat templates."""

import json
import random
import sys
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

DOLLY = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
# Each row pairs the AWQ checkpoint with its dense source.
MODELS = {
    "llama": (
        (
            "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
            "db1f81ad4b8c7e39777509fac66c652eb0a52f91",
        ),
        (
            "NousResearch/Meta-Llama-3.1-8B-Instruct",
            "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
        ),
    ),
    "qwen2": (
        ("Qwen/Qwen2.5-7B-Instruct-AWQ", "b25037543e9394b818fdfca67ab2a00ecc7dd641"),
        ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    ),
    "qwen3": (
        ("Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"),
        ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    ),
}
SEED = 2026
BINS = [(16, 128), (129, 511), (512, 1024)]


def encoder(folder):
    config = json.loads((folder / "tokenizer_config.json").read_text())
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string(config["chat_template"])

    def encode(text):
        prompt = template.render(
            messages=[{"role": "user", "content": text}],
            add_generation_prompt=True,
            enable_thinking=False,
            bos_token=config["bos_token"],
            eos_token=config["eos_token"],
        )
        return tokenizer.encode(prompt, add_special_tokens=False).ids

    return encode


def main(root):
    encoders = {
        m: encoder(root / pair[0][0].split("/")[-1]) for m, pair in MODELS.items()
    }
    rows = list(
        enumerate(map(json.loads, (root / "dolly.jsonl").read_text().splitlines()))
    )
    rng = random.Random(SEED)
    rng.shuffle(rows)
    groups = [[] for _ in BINS]
    categories = {"open_qa", "brainstorming", "summarization", "information_extraction"}
    for index, row in rows:
        cat = row["category"]
        if cat not in categories or (
            cat in {"summarization", "information_extraction"} and not row["context"]
        ):
            continue
        text = (row["instruction"] + "\n\n" + row["context"]).strip()
        ids = {m: encode(text) for m, encode in encoders.items()}
        for group, (lo, hi) in zip(groups, BINS):
            if len(group) < 32 and all(lo <= len(x) <= hi for x in ids.values()):
                group.append({"row": index, "category": cat, "bucket": lo, "ids": ids})
        if all(len(g) == 32 for g in groups):
            break
    assert all(len(g) == 32 for g in groups)
    assert {r["category"] for g in groups for r in g} == categories
    bursts = []
    for group in groups:
        group.sort(key=lambda r: sum(map(len, r["ids"].values())))
        bursts.extend(group[i : i + 8] for i in range(0, 32, 8))
    random.Random(SEED).shuffle(bursts)
    with (root / "prompts.jsonl").open("w") as f:
        for burst in bursts:
            for row in burst:
                print(json.dumps(row), file=f)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
