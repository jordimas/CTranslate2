import copy

import numpy as np
import pytest

transformers = pytest.importorskip("transformers", minversion="5.0")
pytest.importorskip("torch")

if not hasattr(transformers, "Gemma4TextConfig"):
    pytest.skip("This Transformers version has no Gemma 4", allow_module_level=True)

from ctranslate2.converters.transformers import Gemma4Loader  # noqa: E402


def _tiny_config(**kwargs):
    # Same structure as the dense gemma-4-12B/31B checkpoints, with tiny sizes.
    # head_dim != global_head_dim makes the config heterogeneous, and newer
    # Transformers raise on config.head_dim for such configs.
    params = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        num_global_key_value_heads=1,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
    )
    params.update(kwargs)
    return transformers.Gemma4TextConfig(**params)


def test_gemma4_converts_heterogeneous_head_dim():
    config = _tiny_config()
    model = transformers.Gemma4ForCausalLM(config).eval()
    Gemma4Loader().get_model_spec(copy.deepcopy(model))


@pytest.mark.parametrize(
    ("layout", "head_dim"), [("gemm", 16), ("gemm", 64), ("gemv", 16)]
)
def test_gemma4_partial_rope_permutes_packed_qk(layout, head_dim):
    import torch

    from transformers import AwqConfig

    config = _tiny_config(
        hidden_size=128,
        intermediate_size=128,
        head_dim=16,
        global_head_dim=head_dim,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
    )
    model = transformers.Gemma4ForCausalLM(config).half().eval()
    model.config.quantization_config = AwqConfig(version=layout, group_size=32, bits=4)
    generator = torch.Generator().manual_seed(2)

    def pack(codes, gemm=False):
        codes = codes.reshape(codes.shape[0], -1, 8)
        if gemm:
            # Physical order of the eight 4-bit outputs in each AWQ GEMM word.
            codes = codes[..., [0, 2, 4, 6, 1, 3, 5, 7]]
        return (codes << torch.arange(0, 32, 4, dtype=torch.int32)).sum(
            dim=-1, dtype=torch.int32
        )

    def pad_groups(tensor):
        return torch.nn.functional.pad(tensor, (0, (-tensor.shape[1]) % 8))

    for layer in model.model.layers:
        for block, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                linear = getattr(block, name, None)
                if linear is None:
                    continue
                width_in, width_out = linear.in_features, linear.out_features
                codes = torch.randint(
                    0, 16, (width_in, width_out), generator=generator, dtype=torch.int32
                )
                zeros = torch.randint(
                    0,
                    16,
                    (width_in // 32, width_out),
                    generator=generator,
                    dtype=torch.int32,
                )
                scales = torch.rand(
                    width_in // 32, width_out, generator=generator, dtype=torch.float16
                )
                linear.qweight = pack(codes, gemm=True) if layout == "gemm" else pack(codes.T)
                linear.qzeros = (
                    pack(zeros, gemm=True) if layout == "gemm" else pack(pad_groups(zeros.T))
                )
                linear.scales = scales if layout == "gemm" else pad_groups(scales.T)
                linear.codes = codes
                linear.zeros = zeros
                linear.logical_scales = scales

    attention = model.model.layers[1].self_attn
    with torch.no_grad():
        attention.q_norm.weight.copy_(torch.arange(head_dim))
        attention.k_norm.weight.copy_(1 + torch.arange(head_dim))
    q, k = attention.q_proj, attention.k_proj
    rotary_half = head_dim // 8
    perm = [
        *range(rotary_half),
        *range(head_dim // 2, head_dim // 2 + rotary_half),
        *range(rotary_half, head_dim // 2),
        *range(head_dim // 2 + rotary_half, head_dim),
    ]

    def reordered(tensor):
        return tensor.reshape(tensor.shape[0], -1, head_dim)[:, :, perm].flatten(1)

    spec = Gemma4Loader().get_model_spec(model).decoder.layer[1].self_attention
    for field, source in (
        ("weight", "codes"), ("weight_zero", "zeros"), ("weight_scale", "logical_scales")
    ):
        # The K projection also supplies V, which retains its unpermuted channels.
        expected = torch.cat(
            [
                reordered(getattr(q, source)),
                reordered(getattr(k, source)),
                getattr(k, source),
            ],
            dim=1,
        )
        if layout == "gemv":
            expected = expected.T
            if field != "weight":
                expected = pad_groups(expected)
            if field != "weight_scale":
                expected = pack(expected)
        elif field != "weight_scale":
            expected = pack(expected, gemm=True)
        torch.testing.assert_close(getattr(spec.linear[0], field), expected)
    torch.testing.assert_close(spec.q_norm.gamma, torch.arange(head_dim)[perm].half())
    torch.testing.assert_close(spec.k_norm.gamma, (1 + torch.arange(head_dim))[perm].half())
    torch.testing.assert_close(spec.v_norm.gamma, torch.ones(head_dim, dtype=torch.float16))


def test_gemma4_sliding_window_prefill_and_generation(tmp_path):
    import torch

    import ctranslate2

    torch.manual_seed(42)
    config = _tiny_config(max_position_embeddings=128)
    config._attn_implementation = "eager"
    model = transformers.Gemma4ForCausalLM(config).eval()
    spec = Gemma4Loader().get_model_spec(copy.deepcopy(model))
    assert spec.decoder.layer[0].self_attention.absolute_window is True
    assert spec.decoder.layer[1].self_attention.sliding_window == 0

    tokens = ["<pad>", "</s>", "<bos>", "<unk>"] + ["t%d" % i for i in range(4, 64)]
    spec.register_vocabulary(tokens)
    spec.config.bos_token = "<bos>"
    spec.config.eos_token = "</s>"
    spec.config.unk_token = "<unk>"
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.validate()
    spec.optimize(quantization="float32")
    spec.save(str(tmp_path))
    generator = ctranslate2.Generator(str(tmp_path), device="cpu", intra_threads=2)

    for prompt in ([2, 4, 5], [2] + list(range(4, 17))):
        prompt_tokens = [tokens[i] for i in prompt]
        with torch.no_grad():
            expected = model(torch.tensor([prompt])).logits[0].float().numpy()
        actual = np.asarray(generator.forward_batch([prompt_tokens]))[0]
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

        result = generator.generate_batch(
            [prompt_tokens],
            max_length=5,
            min_length=5,
            sampling_topk=1,
            include_prompt_in_result=False,
            return_logits_vocab=True,
        )[0]
        generated = result.sequences_ids[0]
        actual_steps = np.stack([np.asarray(step) for step in result.logits[0][-5:]])
        with torch.no_grad():
            expected_steps = (
                model(torch.tensor([prompt + generated]))
                .logits[0, len(prompt) - 1 : -1]
                .float()
                .numpy()
            )
        # min_length suppresses EOS in the returned generation logits.
        np.testing.assert_allclose(
            np.delete(actual_steps, 1, axis=1),
            np.delete(expected_steps, 1, axis=1),
            atol=1e-5,
            rtol=1e-5,
        )
