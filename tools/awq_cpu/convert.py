"""Memory-bounded conversion for the three pinned decoder architectures."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from ctranslate2.specs import attention_spec, common_spec, transformer_spec


def tensors(folder):
    result = {}
    for path in sorted(folder.glob("*.safetensors")):
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            offset, end = info["data_offsets"]
            assert end + size + 8 <= path.stat().st_size
            data = np.memmap(
                path,
                mode="r",
                offset=8 + size + offset,
                shape=tuple(info["shape"]),
                dtype={
                    "BF16": "uint16",
                    "F16": "float16",
                    "F32": "float32",
                    "I32": "int32",
                }[dtype],
            )
            result[name] = data
    return result


def fp32(data):
    if data.dtype == np.uint16:
        return (data.astype(np.uint32) << 16).view(np.float32)
    return data.astype(np.float32)


def int8(layer, matrices, scratch):
    # Use CT2's per-row quantizer in chunks, including for the embedding and
    # output matrices (these two are unquantized in the AWQ checkpoints).
    shape = (sum(len(x) for x in matrices), matrices[0].shape[1])
    with tempfile.TemporaryFile(dir=scratch) as file:
        layer.weight = np.memmap(file, mode="w+", dtype="int8", shape=shape)
    layer.weight_scale = np.empty(shape[0], dtype=np.float32)
    row = 0
    for x in matrices:
        for start in range(0, len(x), 1024):
            block = common_spec.LinearSpec()
            block.weight = fp32(x[start : start + 1024])
            block.validate()
            block._quantize("int8_float32")
            stop = row + block.weight.shape[0]
            layer.weight[row:stop] = block.weight.numpy()
            layer.weight_scale[row:stop] = block.weight_scale.numpy()
            row = stop


def convert(folder, config_dir, out, awq):
    cfg = json.loads((config_dir / "config.json").read_text())
    q = cfg["quantization_config"]
    assert (
        q["quant_method"],
        q["version"],
        q["group_size"],
        q["bits"],
        q["zero_point"],
    ) == ("awq", "gemm", 128, 4, True)
    rope = cfg.get("rope_scaling") or {}
    q3 = cfg["model_type"] == "qwen3"
    spec = transformer_spec.TransformerDecoderModelSpec.from_config(
        cfg["num_hidden_layers"],
        cfg["num_attention_heads"],
        activation=common_spec.Activation.SWISH,
        ffn_glu=True,
        rms_norm=True,
        rotary_dim=cfg.get("head_dim", 0),
        rotary_interleave=False,
        rotary_scaling_type=attention_spec.RotaryScalingType.Llama3 if rope else None,
        rotary_scaling_factor=rope.get("factor", 1),
        rotary_base=cfg["rope_theta"],
        original_max_position_embeddings=rope.get(
            "original_max_position_embeddings", 0
        ),
        num_heads_kv=cfg["num_key_value_heads"],
        head_dim=cfg.get("head_dim"),
        qk_norm=q3,
        quant_type=common_spec.Quantization.AWQ_GEMM if awq else None,
        quant_bits=4 if awq else None,
        quant_group_size=128 if awq else None,
    )
    # Numeric token strings keep the original IDs, including unused vocabulary slots.
    spec.register_vocabulary(map(str, range(cfg["vocab_size"])))
    spec.config.bos_token = str(cfg["bos_token_id"])
    spec.config.eos_token = str(
        json.loads((config_dir / "generation_config.json").read_text())["eos_token_id"][
            0
        ]
    )
    spec.config.unk_token = ""
    spec.config.layer_norm_epsilon = cfg["rms_norm_eps"]
    out.mkdir(parents=True, exist_ok=True)
    weights = tensors(folder)
    dec = spec.decoder
    dec.scale_embeddings = False
    dec.layer_norm.gamma = fp32(weights["model.norm.weight"])
    int8(dec.embeddings, [weights["model.embed_tokens.weight"]], out)
    int8(dec.projection, [weights["lm_head.weight"]], out)
    for index, layer in enumerate(dec.layer):
        prefix = f"model.layers.{index}."
        attn = layer.self_attention
        if rope:
            attn.rotary_low_freq_factor = rope["low_freq_factor"]
            attn.rotary_high_freq_factor = rope["high_freq_factor"]
        attn.layer_norm.gamma = fp32(weights[prefix + "input_layernorm.weight"])
        layer.ffn.layer_norm.gamma = fp32(
            weights[prefix + "post_attention_layernorm.weight"]
        )
        if q3:
            attn.q_norm.gamma = fp32(weights[prefix + "self_attn.q_norm.weight"])
            attn.k_norm.gamma = fp32(weights[prefix + "self_attn.k_norm.weight"])
        for target, names in [
            (
                attn.linear[0],
                ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            ),
            (attn.linear[1], ["self_attn.o_proj"]),
            (layer.ffn.linear_0, ["mlp.gate_proj"]),
            (layer.ffn.linear_0_noact, ["mlp.up_proj"]),
            (layer.ffn.linear_1, ["mlp.down_proj"]),
        ]:

            def get(field, prefix=prefix, names=names):
                return [weights[prefix + n + "." + field] for n in names]

            if awq:
                for attr, field in [
                    ("weight", "qweight"),
                    ("weight_zero", "qzeros"),
                    ("weight_scale", "scales"),
                ]:
                    parts = get(field)
                    if field == "scales":
                        parts = list(map(fp32, parts))
                    setattr(
                        target,
                        attr,
                        parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1),
                    )
            else:
                int8(target, get("weight"), out)
            if prefix + names[0] + ".bias" in weights:
                target.bias = np.concatenate(list(map(fp32, get("bias"))))
    spec.validate()
    spec.save(str(out))


if __name__ == "__main__":
    convert(*map(Path, sys.argv[1:4]), awq=sys.argv[4] == "awq")
