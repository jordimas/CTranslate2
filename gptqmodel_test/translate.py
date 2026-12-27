"""English to Catalan on the first 200 FLORES-200 devtest sentences, one engine per process.
Usage: translate.py {hf,gptqmodel,ct2-awq,ct2-int8,ct2-master-awq} MODEL_DIR TOKENIZER_DIR OUTPUT.json
Set DEVICE=cuda to run on a GPU (default: cpu).
"""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import torch

engine, model_dir, tokenizer_dir, output = sys.argv[1:5]
if engine == "gptqmodel":
    from gptqmodel import GPTQModel
from transformers import AutoTokenizer, GenerationConfig

device = os.environ.get("DEVICE", "cpu")
torch_dtype = torch.float16 if device == "cuda" else torch.float32
torch.set_num_threads(16)
data = Path(__file__).resolve().parent / "flores200"
sources = (data / "eng_Latn.devtest").read_text().splitlines()[:200]
references = (data / "cat_Latn.devtest").read_text().splitlines()[:200]

tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
generation_config = Path(tokenizer_dir) / "generation_config.json"
eos = (GenerationConfig.from_pretrained(tokenizer_dir).eos_token_id
       if generation_config.is_file() else None)
if eos is None:
    eos = tokenizer.eos_token_id
stop = eos if isinstance(eos, list) else [eos]
if not stop or any(token is None for token in stop):
    raise ValueError(f"No end-of-sequence token for {tokenizer_dir}")

def encode(sentence):
    prompt = ("Translate the following English sentence into Catalan. "
              "Reply with only the translation.\n\n" + sentence)
    if not tokenizer.chat_template:
        return tokenizer.encode(prompt + "\n\nCatalan:")
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tokenizer.encode(text, add_special_tokens=False)

if engine.startswith("ct2"):
    import ctranslate2
    awq = engine in ("ct2-awq", "ct2-master-awq")
    if device == "cuda":
        compute_type = "float16" if awq else "int8_float16"
    else:
        compute_type = "float32" if awq else "int8_float32"
    generator = ctranslate2.Generator(model_dir, device=device, compute_type=compute_type,
                                      inter_threads=1, intra_threads=16)

    def generate(ids):
        result = generator.generate_batch([tokenizer.convert_ids_to_tokens(ids)], beam_size=1,
                                          max_length=128, end_token=stop,
                                          include_prompt_in_result=False)
        return result[0].sequences_ids[0]
else:
    if engine == "gptqmodel":
        model = GPTQModel.load(model_dir, device=device, dtype=torch_dtype).model
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch_dtype).to(device)
    model.eval()

    def generate(ids):
        inputs = torch.tensor([ids], device=device)
        with torch.inference_mode():
            out = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                 do_sample=False, num_beams=1, max_new_tokens=128,
                                 eos_token_id=stop, pad_token_id=stop[0])
        return out[0, len(ids):].tolist()

generate(encode("Hello."))  # warm-up
hypotheses, tokens, seconds = [], 0, 0.0
for i, sentence in enumerate(sources):
    ids = encode(sentence)
    start = perf_counter()
    new = generate(ids)
    seconds += perf_counter() - start
    new = [t for t in new if t not in stop]
    tokens += len(new)
    hypotheses.append(" ".join(tokenizer.decode(new, skip_special_tokens=True).split()))
    if i % 20 == 0:
        print(i, tokens, round(seconds, 1), flush=True)

import sacrebleu
bleu = sacrebleu.corpus_bleu(hypotheses, [references])
Path(output).write_text(json.dumps({
    "engine": engine, "bleu": bleu.score, "tokens": tokens, "seconds": seconds,
    "tokens_per_second": tokens / seconds, "signature": str(bleu),
    "sources": sources, "references": references, "hypotheses": hypotheses}, ensure_ascii=False))
print(engine, bleu.score, tokens / seconds)
