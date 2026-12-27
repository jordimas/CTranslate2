"""Qwen3.5/3.8 dense (gated DeltaNet + gated attention) on a tiny model."""

import numpy as np
import pytest

transformers = pytest.importorskip("transformers", minversion="5.22")
torch = pytest.importorskip("torch")

if not hasattr(transformers, "Qwen3_5TextConfig"):
    pytest.skip("This Transformers version has no Qwen3.5", allow_module_level=True)

import ctranslate2  # noqa: E402

from ctranslate2.converters.transformers import Qwen3_5Loader  # noqa: E402
from ctranslate2.specs.common_spec import LinearSpec, Quantization  # noqa: E402

VOCAB = 64
TOKENS = ["<pad>", "</s>", "<bos>", "<unk>"] + ["t%d" % i for i in range(4, VOCAB)]


def _config(**kwargs):
    params = dict(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
        },
        tie_word_embeddings=False,
    )
    params.update(kwargs)
    return transformers.Qwen3_5TextConfig(**params)


def _randomize(model, seed):
    # Make the DeltaNet gates and norms non-trivial so that every code path matters.
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            gate_or_norm = name.endswith(("A_log", "dt_bias")) or "norm" in name
            std = 0.5 if gate_or_norm else 0.15
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)


def _build(tmp_path, quantization="float32", split_delta_gates=False, **config_kwargs):
    torch.manual_seed(7)
    config = _config(**config_kwargs)
    model = transformers.Qwen3_5ForCausalLM(config).eval()
    _randomize(model, 11)
    spec = Qwen3_5Loader().get_model_spec(model)
    if split_delta_gates:
        for layer in spec.decoder.layer:
            attn = layer.linear_attention
            if isinstance(attn, str):
                continue
            width = 2 * int(attn.num_value_heads)
            attn.gate_proj = LinearSpec()
            attn.gate_proj.weight = attn.in_proj.weight[-width:]
            attn.in_proj.weight = attn.in_proj.weight[:-width]
    spec.register_vocabulary(TOKENS)
    spec.config.bos_token = "<bos>"
    spec.config.eos_token = "</s>"
    spec.config.unk_token = "<unk>"
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.validate()
    spec.optimize(quantization=quantization)
    tmp_path.mkdir(exist_ok=True)
    spec.save(str(tmp_path))
    return tmp_path


def _generator(path, **kwargs):
    return ctranslate2.Generator(str(path), intra_threads=2, **kwargs)


def _devices():
    devices = ["cpu"]
    if ctranslate2.get_cuda_device_count():
        devices.append("cuda")
    if getattr(ctranslate2, "get_mps_device_count", lambda: 0)():
        devices.append("mps")
    return devices


@pytest.fixture(scope="module", params=_devices())
def tiny(tmp_path_factory, request):
    path = _build(tmp_path_factory.mktemp("qwen3_5"))
    return _generator(path, device=request.param, compute_type="float32")


def _prompt(n, offset=0):
    rng = np.random.RandomState(100 + n + offset)
    return [2] + [int(i) for i in rng.randint(4, VOCAB, size=n - 1)]


def _tokens(ids):
    return [TOKENS[i] for i in ids]


def _forward(generator, ids):
    logits = generator.forward_batch([_tokens(ids)])
    logits = logits.to_device(ctranslate2.Device.cpu).to(ctranslate2.DataType.float32)
    return np.asarray(logits)[0]


def _generate(generator, batch, length, **kwargs):
    results = generator.generate_batch(
        [_tokens(ids) for ids in batch],
        max_length=length,
        min_length=length,
        sampling_topk=1,
        include_prompt_in_result=False,
        **kwargs,
    )
    return [result.sequences_ids[0] for result in results]


def _assert_logits_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_load_preserves_fp32_delta_weights(tmp_path, dtype):
    model = transformers.Qwen3_5ForCausalLM(_config())
    _randomize(model, 11)
    model.save_pretrained(tmp_path)
    cls = Qwen3_5Loader().get_model_class(model.config, type(model))
    loaded = cls.from_pretrained(tmp_path, dtype=dtype)
    original = model.model.layers[0].linear_attn
    actual = loaded.model.layers[0].linear_attn
    assert actual.in_proj_qkv.weight.dtype == dtype
    torch.testing.assert_close(actual.norm.weight, original.norm.weight, rtol=0, atol=0)
    torch.testing.assert_close(actual.A_log, original.A_log, rtol=0, atol=0)


def test_zero_centered_rmsnorm():
    model = transformers.Qwen3_5ForCausalLM(_config()).bfloat16()
    # Adding 1 before BF16 conversion would round this adjustment away.
    with torch.no_grad():
        model.model.norm.weight.fill_(0.001)
    decoder = Qwen3_5Loader().get_model_spec(model).decoder
    assert decoder.layer_norm.layer_norm_use_residual is True
    torch.testing.assert_close(decoder.layer_norm.gamma, model.model.norm.weight)
    assert decoder.layer[0].linear_attention.norm.layer_norm_use_residual is not True


def test_spec_layout():
    model = transformers.Qwen3_5ForCausalLM(_config()).eval()
    layers = Qwen3_5Loader().get_model_spec(model).decoder.layer
    is_linear = [not isinstance(layer.linear_attention, str) for layer in layers]
    assert is_linear == [True, True, True, False]
    assert not hasattr(layers[0], "self_attention")
    assert layers[3].self_attention.output_gate is True
    assert layers[3].self_attention.rotary_dim == 8
    # [qkv | z | b | a] and [q | k | v | gate] fused projections.
    linear_in_proj = layers[0].linear_attention.in_proj
    assert tuple(linear_in_proj.weight.shape) == (2 * 16 + 32 + 32 + 4 + 4, 32)
    full_in_proj = layers[3].self_attention.linear[0]
    assert tuple(full_in_proj.weight.shape) == (64 + 32 + 32 + 64, 32)


@pytest.mark.parametrize(
    ("layout", "quant_type", "axis"),
    [("gemm", Quantization.AWQ_GEMM, 1), ("gemv", Quantization.AWQ_GEMV, 0)],
)
@torch.no_grad()
def test_awq_spec_rearranges_packed_qwen35_projections(layout, quant_type, axis):
    from types import SimpleNamespace

    model = transformers.Qwen3_5ForCausalLM(
        _config(
            hidden_size=128,
            intermediate_size=128,
            head_dim=32,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
        )
    ).eval()
    model.config.quantization_config = {
        "quant_method": "awq",
        "format": layout,
        "bits": 4,
        "group_size": 128,
    }

    def pack(attn, name, offset):
        source = getattr(attn, name)
        in_features, out_features = source.in_features, source.out_features
        groups = in_features // 128
        if axis == 1:
            shapes = ((in_features, out_features // 8), (groups, out_features),
                      (groups, out_features // 8))
        else:
            zero_width = (groups + 7) // 8
            shapes = ((out_features, in_features // 8), (out_features, zero_width * 8),
                      (out_features, zero_width))
        packed = torch.nn.Module()
        for field, shape, dtype in zip(
            ("qweight", "scales", "qzeros"), shapes,
            (torch.int32, torch.float16, torch.int32),
        ):
            values = offset + torch.arange(shape[axis])
            view_shape = (-1, 1) if axis == 0 else (1, -1)
            packed.register_buffer(field, values.reshape(view_shape).expand(shape).to(dtype))
        setattr(attn, name, packed)
        return packed

    delta = model.model.layers[0].linear_attn
    qkv = pack(delta, "in_proj_qkv", 1)
    z = pack(delta, "in_proj_z", 300)
    gates = torch.cat([delta.in_proj_b.weight, delta.in_proj_a.weight])

    attention = model.model.layers[1].self_attn
    q = pack(attention, "q_proj", 1)
    k = pack(attention, "k_proj", 300)
    v = pack(attention, "v_proj", 400)
    tokenizer = SimpleNamespace(
        bos_token="<bos>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>",
        get_vocab=lambda: {token: index for index, token in enumerate(TOKENS)},
    )
    spec = Qwen3_5Loader()(model, tokenizer)
    assert spec.config.quantization_type == quant_type
    delta_spec = spec.decoder.layer[0].linear_attention
    torch.testing.assert_close(delta_spec.gate_proj.weight, gates)
    projection = spec.decoder.layer[1].self_attention.linear[0]

    for spec_name, packed_name in zip(
        ("weight", "weight_scale", "weight_zero"), ("qweight", "scales", "qzeros")
    ):
        expected_delta = torch.cat([getattr(qkv, packed_name), getattr(z, packed_name)], dim=axis)
        torch.testing.assert_close(getattr(delta_spec.in_proj, spec_name), expected_delta)
        q_parts = getattr(q, packed_name).chunk(8, dim=axis)
        expected_attention = torch.cat(
            [*q_parts[::2], getattr(k, packed_name), getattr(v, packed_name), *q_parts[1::2]],
            dim=axis,
        )
        torch.testing.assert_close(getattr(projection, spec_name), expected_attention)

    spec.validate()


def test_split_delta_gate_projection_matches_fused(tmp_path):
    fused = _generator(_build(tmp_path / "fused"))
    split = _generator(_build(tmp_path / "split", split_delta_gates=True))
    _assert_logits_close(_forward(split, _prompt(12)), _forward(fused, _prompt(12)))


@pytest.mark.parametrize("length", [1, 7, 100])
def test_causal_prefix_logits(tiny, length):
    ids = _prompt(length)
    extended = _forward(tiny, ids + _prompt(5))
    _assert_logits_close(extended[:length], _forward(tiny, ids))


def test_padded_batch_logits(tiny):
    # Right padding must not leak into the real positions of shorter sequences.
    batch = [_prompt(n, offset=k) for k, n in enumerate((3, 12, 7))]
    logits = tiny.forward_batch([_tokens(ids) for ids in batch])
    actual = np.asarray(logits.to_device(ctranslate2.Device.cpu))
    for row, ids in zip(actual, batch):
        _assert_logits_close(row[: len(ids)], _forward(tiny, ids))


@pytest.mark.parametrize("length", [1, 4, 40])
def test_greedy_generation_matches_full_forward(tiny, length):
    # Cached decode (conv history + delta state + KV cache) equals the full forward.
    ids = _prompt(length)
    sequence = _generate(tiny, [ids], 12)[0]
    logits = _forward(tiny, ids + sequence[:-1])
    np.testing.assert_array_equal(sequence, logits[length - 1 :].argmax(axis=-1))


def test_mixed_length_batch_generation(tiny):
    batch = [_prompt(n, offset=k) for k, n in enumerate((2, 9, 5))]
    expected = [_generate(tiny, [ids], 8)[0] for ids in batch]
    assert _generate(tiny, batch, 8) == expected


def test_beam_search_keeps_state_per_beam(tiny):
    # With beams the recurrent state must be reordered with the hypotheses: rescoring
    # each returned hypothesis with a full forward pass must give the reported score.
    ids = _prompt(6)
    result = tiny.generate_batch(
        [_tokens(ids)],
        beam_size=3,
        num_hypotheses=3,
        max_length=7,
        length_penalty=0,
        return_scores=True,
        return_end_token=True,
        include_prompt_in_result=False,
    )[0]
    for sequence, score in zip(result.sequences_ids, result.scores):
        logits = torch.tensor(_forward(tiny, ids + sequence)).log_softmax(-1)
        expected = sum(
            float(logits[len(ids) - 1 + i, token]) for i, token in enumerate(sequence)
        )
        assert score == pytest.approx(expected, abs=2e-3)


def test_static_prompt_cache_matches(tiny):
    ids = _prompt(10)
    plain = _generate(tiny, [ids], 6)
    for _ in range(2):  # Second call reads the cached state.
        cached = _generate(
            tiny,
            [ids[6:]],
            6,
            static_prompt=_tokens(ids[:6]),
            cache_static_prompt=True,
        )
        assert cached == plain


def test_unsupported_layer_type_is_rejected():
    model = transformers.Qwen3_5ForCausalLM(_config()).eval()
    model.config.layer_types[0] = "unknown"
    with pytest.raises(NotImplementedError):
        Qwen3_5Loader().get_model_spec(model)


# Used both as stored quantizations and as requested compute types.
_DTYPES = (
    "float32",
    "float16",
    "bfloat16",
    "int8",
    "int8_float32",
    "int8_float16",
    "int8_bfloat16",
    "int16",
)


@pytest.mark.parametrize(
    "device,quantization,compute_type",
    [
        (device, quantization, compute_type)
        for device in _devices()
        for quantization in _DTYPES
        for compute_type in sorted(ctranslate2.get_supported_compute_types(device))
    ],
)
def test_dtype_matrix(tmp_path, device, quantization, compute_type):
    """Check forward and generation for each supported compute type."""
    path = _build(tmp_path, quantization=quantization)
    generator = _generator(path, device=device, compute_type=compute_type)
    ids = _prompt(24)
    actual = _forward(generator, ids)
    assert actual.shape == (len(ids), VOCAB)
    assert np.isfinite(actual).all()
    assert len(_generate(generator, [ids[:5]], 8)[0]) == 8
