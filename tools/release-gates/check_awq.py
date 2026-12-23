"""Check a GPTQModel AWQ export and its CT2 conversion on held-out text."""

import argparse
import gc
import json
import math
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path


def read_samples(path):
    samples = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [sample for sample in samples if sample]


def token_nll(logits, target_ids):
    import numpy as np

    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim != 2 or logits.shape[0] != len(target_ids):
        raise ValueError(f"Expected one row of logits per target, got {logits.shape}")
    targets = logits[np.arange(len(target_ids)), target_ids]
    if not np.isfinite(targets).all() or np.isnan(logits).any() or np.isposinf(logits).any():
        raise ValueError("Invalid logits or non-finite target logits")
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_normalizer = np.log(np.exp(shifted).sum(axis=-1))
    return log_normalizer - shifted[np.arange(len(target_ids)), target_ids]


def reference_nll(model, inputs, first_target=1):
    import torch

    with torch.inference_mode():
        input_ids = torch.tensor([inputs[:-1]], device="cuda")
        logits = model(input_ids=input_ids, use_cache=False).logits[0]
        return token_nll(logits[first_target - 1 :].float().cpu().numpy(), inputs[first_target:])


def check_ct2(model_dir, tokenizer, evaluation, decode_steps):
    import ctranslate2
    import numpy as np

    generator = ctranslate2.Generator(str(model_dir), device="cuda")
    scores, continuations = [], []
    for ids in evaluation:
        logits = generator.forward_batch([ids[:-1]]).to_device(ctranslate2.Device.cpu)
        scores.append(token_nll(np.asarray(logits)[0], ids[1:]))

        prompt = ids[: max(1, len(ids) // 2)]
        result = generator.generate_batch(
            [tokenizer.convert_ids_to_tokens(prompt)],
            end_token=[],
            include_prompt_in_result=False,
            max_length=decode_steps,
            return_logits_vocab=True,
        )[0]
        generated = result.sequences_ids[0]
        if len(generated) != decode_steps:
            raise ValueError(f"Expected {decode_steps} decode steps, got {len(generated)}")
        logits = [
            np.asarray(step.to_device(ctranslate2.Device.cpu)) for step in result.logits[0]
        ]
        continuations.append((prompt + generated, len(prompt), token_nll(logits, generated)))
    return np.concatenate(scores), continuations


def check(args, calibration, evaluation_text, directory):
    import ctranslate2
    import torch

    if not torch.cuda.is_available() or not ctranslate2.get_cuda_device_count():
        raise RuntimeError("This check requires CUDA-enabled PyTorch and CTranslate2")
    if torch.cuda.get_device_capability() < (7, 5):
        raise RuntimeError("CTranslate2 AWQ requires CUDA compute capability 7.5 or newer")

    import numpy as np
    import transformers
    from gptqmodel import CalibrationConfig, GPTQModel
    from gptqmodel.quantization import AWQConfig, FORMAT
    from huggingface_hub import snapshot_download

    source = args.model
    if not Path(source).is_dir():
        source = snapshot_download(source, revision=args.revision)
    tokenizer = transformers.AutoTokenizer.from_pretrained(source)
    evaluation = [tokenizer.encode(text)[: args.max_tokens] for text in evaluation_text]
    if any(len(ids) < 2 for ids in evaluation):
        raise ValueError("Every evaluation sample must contain at least two tokens")

    awq_dir = directory / "awq"
    ct2_dir = directory / "ct2"
    print("Scoring the source checkpoint and exporting AWQ", file=sys.stderr)
    config = AWQConfig(
        bits=4, group_size=args.group_size, sym=False, format=FORMAT(args.format)
    )
    model = GPTQModel.load(source, quantize_config=config, device="cuda")
    model.model.eval()
    dense = np.concatenate([reference_nll(model, ids) for ids in evaluation])
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1))
    model.save(str(awq_dir))
    tokenizer.save_pretrained(awq_dir)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    exported = json.loads((awq_dir / "config.json").read_text(encoding="utf-8"))
    quantization = exported["quantization_config"]
    expected = dict(quant_method="awq", version=args.format, bits=4, group_size=args.group_size)
    if any(quantization.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Exported AWQ metadata does not match {expected}")

    print("Converting the exported checkpoint and running CT2 prefill and decode", file=sys.stderr)
    ctranslate2.converters.TransformersConverter(str(awq_dir)).convert(str(ct2_dir))
    ct2_scores, continuations = check_ct2(ct2_dir, tokenizer, evaluation, args.decode_steps)

    print("Reloading the AWQ export as the reference", file=sys.stderr)
    reference = GPTQModel.load(str(awq_dir), device="cuda")
    reference.model.eval()
    packed = np.concatenate([reference_nll(reference, ids) for ids in evaluation])
    decode_errors = [
        np.abs(reference_nll(reference, ids, offset) - scores)
        for ids, offset, scores in continuations
    ]
    return {
        "source": source,
        "model_type": exported["model_type"],
        "format": args.format,
        "group_size": args.group_size,
        "evaluation_tokens": len(dense),
        "decode_tokens": len(continuations) * args.decode_steps,
        "dense_nll": float(dense.mean()),
        "awq_nll": float(packed.mean()),
        "ct2_nll": float(ct2_scores.mean()),
        "quantization_nll_increase": float(packed.mean() - dense.mean()),
        "ct2_prefill_token_nll_mae": float(np.abs(ct2_scores - packed).mean()),
        "ct2_decode_token_nll_mae": float(np.concatenate(decode_errors).mean()),
        "versions": {
            "ctranslate2": ctranslate2.__version__,
            "gptqmodel": version("gptqmodel"),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "gpu": torch.cuda.get_device_name(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub model ID or local checkpoint")
    parser.add_argument("--revision", help="Hub revision. Pin a commit for repeatable checks.")
    parser.add_argument("--calibration", required=True, type=Path, help="One sample per line")
    parser.add_argument(
        "--evaluation", required=True, type=Path, help="Held-out samples, one per line"
    )
    parser.add_argument("--format", choices=("gemm", "gemv"), default="gemm")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--max-quantization-nll-increase", type=float, required=True)
    parser.add_argument("--max-ct2-token-nll-mae", type=float, required=True)
    args = parser.parse_args()
    if args.group_size < 1 or args.max_tokens < 2 or args.decode_steps < 2:
        parser.error("Use a positive group size and at least two tokens and decode steps")
    limits = {
        "quantization_nll_increase": args.max_quantization_nll_increase,
        "ct2_prefill_token_nll_mae": args.max_ct2_token_nll_mae,
        "ct2_decode_token_nll_mae": args.max_ct2_token_nll_mae,
    }
    if any(not math.isfinite(limit) or limit < 0 for limit in limits.values()):
        parser.error("Quality thresholds must be finite and nonnegative")
    calibration = read_samples(args.calibration)
    evaluation = read_samples(args.evaluation)
    if not calibration or not evaluation or set(calibration).intersection(evaluation):
        parser.error("Use nonempty calibration and evaluation files with no shared samples")

    with tempfile.TemporaryDirectory(prefix="ct2-awq-") as temp_dir:
        report = check(args, calibration, evaluation, Path(temp_dir))
    failures = [metric for metric, limit in limits.items() if report[metric] > limit]
    report.update(thresholds=limits, failures=failures, passed=not failures)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
