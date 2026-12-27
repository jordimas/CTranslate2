from types import SimpleNamespace

import numpy as np
import pytest

from ctranslate2.converters.transformers import (
    TransformersConverter,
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


@pytest.mark.parametrize("layout", ["gemm", "gemv"])
def test_bart_awq_rejected_before_loading(tmp_path, layout):
    transformers = pytest.importorskip("transformers")
    config = transformers.BartConfig()
    config.quantization_config = {
        "quant_method": "awq",
        "format": layout,
        "bits": 4,
        "group_size": 128,
    }
    config.save_pretrained(tmp_path)

    output_dir = tmp_path / "converted"
    with pytest.raises(
        NotImplementedError, match="AWQ conversion is not supported for BART"
    ):
        TransformersConverter(str(tmp_path)).convert(str(output_dir))
    assert not output_dir.exists()


def test_awq_checkpoint_load_requires_packed_tensors():
    _check_awq_load({"missing_keys": {"model.layer.qzeros_format"}})
    with pytest.raises(ValueError, match="missing_keys: model.layer.qzeros"):
        _check_awq_load({"missing_keys": {"model.layer.qzeros"}})
