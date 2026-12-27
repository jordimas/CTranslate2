from types import SimpleNamespace

import numpy as np
import pytest

from ctranslate2.converters.transformers import (
    BartLoader,
    _check_awq_load,
    _get_awq_quantization_type,
)
from ctranslate2.converters.utils import fuse_linear
from ctranslate2.specs.common_spec import LinearSpec, Quantization


@pytest.mark.parametrize("field", ["format", "version"])
@pytest.mark.parametrize(
    ("layout", "expected"),
    [("gemm", Quantization.AWQ_GEMM), ("gemv", Quantization.AWQ_GEMV), ("gemv_fast", None)],
)
def test_awq_layout_metadata(field, layout, expected):
    assert _get_awq_quantization_type(SimpleNamespace(**{field: layout})) == expected


@pytest.mark.parametrize("axis", [0, 1], ids=["gemv", "gemm"])
def test_fuse_awq_qkv_preserves_bias(axis):
    projections = [LinearSpec() for _ in range(3)]
    for index, (projection, output_size) in enumerate(zip(projections, (32, 16, 16))):
        if axis == 0:
            weight_shape = (output_size, 32)
            scale_shape = (output_size, 8)
            zero_shape = (output_size, 1)
        else:
            weight_shape = (256, output_size // 8)
            scale_shape = (2, output_size)
            zero_shape = (2, output_size // 8)
        projection._awq_output_axis = axis
        projection.weight = np.full(weight_shape, index, dtype=np.int32)
        projection.weight_scale = np.full(scale_shape, index + 1, dtype=np.float16)
        projection.weight_zero = np.full(zero_shape, index + 2, dtype=np.int32)

    projections[0].bias = np.arange(32, dtype=np.float16)
    projections[2].bias = -np.arange(16, dtype=np.float16)

    fused = LinearSpec()
    fuse_linear(fused, projections)

    expected = np.concatenate(
        [projections[0].bias, np.zeros(16, dtype=np.float16), projections[2].bias]
    )
    np.testing.assert_array_equal(fused.bias, expected, strict=True)



@pytest.mark.parametrize(
    ("layout", "quant_type", "axis"),
    [("gemm", Quantization.AWQ_GEMM, 1), ("gemv", Quantization.AWQ_GEMV, 0)],
)
def test_bart_uses_shared_awq_linear_conversion(layout, quant_type, axis):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.BartConfig(
        vocab_size=32,
        d_model=128,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
    )
    model = transformers.BartForConditionalGeneration(config)
    config.quantization_config = {
        "quant_method": "awq",
        "format": layout,
        "bits": 4,
        "group_size": 128,
    }
    for stack in (model.model.encoder, model.model.decoder):
        layer = stack.layers[0]
        for index, name in enumerate(("q_proj", "k_proj", "v_proj")):
            weight_shape = (128, 16)
            scale_shape = (1, 128) if axis == 1 else (128, 8)
            zero_shape = (1, 16) if axis == 1 else (128, 1)
            packed = torch.nn.Module()
            packed.qweight = torch.full(weight_shape, index, dtype=torch.int32)
            packed.scales = torch.full(scale_shape, index + 1, dtype=torch.float16)
            packed.qzeros = torch.full(zero_shape, index + 2, dtype=torch.int32)
            setattr(layer.self_attn, name, packed)

    tokenizer = SimpleNamespace(
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        convert_ids_to_tokens=lambda _: "</s>",
        get_vocab=lambda: {str(i): i for i in range(config.vocab_size)},
    )
    spec = BartLoader()(model, tokenizer)
    assert spec.config.quantization_type == quant_type
    for stack in (spec.encoder, spec.decoder):
        projection = stack.layer[0].self_attention.linear[0]
        for index, part in enumerate(projection.weight.chunk(3, dim=axis)):
            assert torch.all(part == index)
        for index, part in enumerate(projection.weight_scale.chunk(3, dim=axis)):
            assert torch.all(part == index + 1)
        for index, part in enumerate(projection.weight_zero.chunk(3, dim=axis)):
            assert torch.all(part == index + 2)
    spec.validate()
    spec.optimize(quantization="float32")
    weight = spec.encoder.layer[0].self_attention.linear[0].weight
    if isinstance(weight, str):
        weight = spec.variables()[weight]
    assert weight.dtype == "int32"


def test_awq_checkpoint_load_requires_packed_tensors():
    _check_awq_load({"missing_keys": {"model.layer.qzeros_format"}})
    with pytest.raises(ValueError, match="missing_keys: model.layer.qzeros"):
        _check_awq_load({"missing_keys": {"model.layer.qzeros"}})
