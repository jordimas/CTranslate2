"""Diagnostics only (not part of the real test suite): int8 accuracy per backend."""

import os

import numpy as np
import pytest
from test_gemma_conversion import (  # noqa: F401
    _generation_logits,
    _reference_logits,
    gemma2_attention_case,
)

import ctranslate2


def _stats(a, b):
    d = np.abs(a - b)
    return "max=%.4f mean=%.4f rms=%.4f" % (d.max(), d.mean(), np.sqrt((d**2).mean()))


def test_int8_diag(gemma2_attention_case, request):
    _, model, _, tokens, path = gemma2_attention_case
    variant = request.node.callspec.id
    prompts = [[2] + [4 + (i * 7) % 60 for i in range(n - 1)] for n in (3, 5, 13)]
    non_eos = [i for i in range(len(tokens)) if i != 1]
    batch = [[tokens[i] for i in ids] for ids in prompts]

    def run(compute_type):
        g = ctranslate2.Generator(path, device="cpu", compute_type=compute_type)
        return g.generate_batch(
            batch,
            max_length=1,
            min_length=1,
            sampling_topk=1,
            include_prompt_in_result=False,
            return_logits_vocab=True,
        )

    r32, r8 = run("float32"), run("int8_float32")
    out = os.environ.get("DIAG_OUT")
    ref_all, f32_all, i8_all = [], [], []
    for prefix, a, b in zip(prompts, r32, r8):
        ids = b.sequences_ids[0]
        ref = _reference_logits(model, prefix, ids)[:, non_eos]
        ref_all.append(ref)
        f32_all.append(_generation_logits(a, 1)[:, non_eos])
        i8_all.append(_generation_logits(b, 1)[:, non_eos])
    ref, f32, i8 = (np.concatenate(x) for x in (ref_all, f32_all, i8_all))
    print(
        "DIAG %s | ct2fp32-vs-hf %s | int8-vs-hf %s | int8-vs-ct2fp32 %s | "
        "logit_std=%.3f"
        % (variant, _stats(f32, ref), _stats(i8, ref), _stats(i8, f32), ref.std())
    )
    if out:
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, "int8_%s.npy" % variant), i8)
        np.save(os.path.join(out, "ref_%s.npy" % variant), ref)
