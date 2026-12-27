"""Compare CTranslate2 logits with GPTQModel on the same AWQ checkpoint.
Usage: compare.py SOURCE AWQ_DIR CT2_DIR {cpu,cuda}
"""
import sys

import gptqmodel
import numpy as np
import torch
from gptqmodel import GPTQModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import ctranslate2

source, awq_dir, ct2_dir, device = sys.argv[1:5]
torch.set_num_threads(16)
torch_dtype = torch.float16 if device == "cuda" else torch.float32
prompts = [
    "The train leaves at eight. Please bring your ticket and",
    "Explain how a heat pump heats a home in winter. A heat pump",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "The capital of France is",
    "In 1969, the first humans landed on the Moon. The mission was",
    "To make a simple tomato sauce, start by heating olive oil and",
]
tokenizer = AutoTokenizer.from_pretrained(awq_dir)
batch = [tokenizer.encode(p) for p in prompts]

def torch_logprobs(model):
    with torch.inference_mode():
        return [torch.log_softmax(model(input_ids=torch.tensor([ids], device=device)).logits[0].float(), -1).cpu()
                for ids in batch]

reference = torch_logprobs(GPTQModel.load(awq_dir, device=device, dtype=torch_dtype).model.eval())
dense = torch_logprobs(AutoModelForCausalLM.from_pretrained(source, dtype=torch_dtype).to(device).eval())

engine = ctranslate2.Generator(ct2_dir, device=device,
                               compute_type="float32" if device == "cpu" else "float16")
print("CT2", engine.device, engine.compute_type)
ct2 = []
for ids in batch:
    out = engine.forward_batch([tokenizer.convert_ids_to_tokens(ids)], return_log_probs=True)
    ct2.append(torch.from_numpy(np.array(out.to_device(ctranslate2.Device.cpu)
                                         .to(ctranslate2.DataType.float32)))[0])

def stats(name, a, b):
    n = sum(len(x) for x in b)
    kl = sum((y.exp() * (y - x[:, :y.shape[1]])).sum().item() for x, y in zip(a, b)) / n
    top1 = sum((x[:, :y.shape[1]].argmax(-1) == y.argmax(-1)).sum().item() for x, y in zip(a, b)) / n
    print(f"{name:32s} tokens={n} top1={top1:.1%} KL={kl:.4f} nats/token")

stats("CT2 vs GPTQModel (same weights)", ct2, reference)
stats("CT2 vs unquantized", ct2, dense)
stats("GPTQModel vs unquantized", reference, dense)

if device == "cpu":
    # Control: emulate the CPU kernel's per-row signed INT8 activations in GPTQModel.
    def int8_rows(module, args):
        x = args[0]
        scale = 127 / x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        return ((x * scale).round() / scale,) + args[1:]

    emulated = GPTQModel.load(awq_dir, device=device, dtype=torch.float32).model.eval()
    hooked = [m.register_forward_pre_hook(int8_rows) for m in emulated.modules() if hasattr(m, "qweight")]
    print("hooked layers", len(hooked))
    stats("CT2 vs GPTQModel+INT8 act.", ct2, torch_logprobs(emulated))
