"""Copy a GPTQModel checkpoint, restoring Qwen2 tensor names and casting BF16 (FP32 is exact).
Usage: rename.py INPUT OUTPUT [float32|float16]
"""
import json
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

source, output = sys.argv[1:3]
dtype = sys.argv[3] if len(sys.argv) > 3 else "float32"
shutil.copytree(source, output)
names = {".self_attn.q.": ".self_attn.q_proj.", ".self_attn.k.": ".self_attn.k_proj.",
         ".self_attn.v.": ".self_attn.v_proj.", ".self_attn.out.": ".self_attn.o_proj.",
         ".mlp.gate.": ".mlp.gate_proj.", ".mlp.up.": ".mlp.up_proj.", ".mlp.down.": ".mlp.down_proj.",
         ".token_embedding.": ".embed_tokens."}

def restore(key):
    for old, new in names.items():
        key = key.replace(old, new)
    return key

path = f"{output}/model.safetensors"
metadata = safe_open(path, "pt").metadata()
tensors = {restore(k): v.to(getattr(torch, dtype)) if v.dtype == torch.bfloat16 else v.clone() for k, v in load_file(path).items()}
save_file(tensors, path, metadata=metadata)
with open(f"{output}/config.json") as f:
    config = json.load(f)
config["torch_dtype"] = config["dtype"] = dtype
with open(f"{output}/config.json", "w") as f:
    json.dump(config, f)
