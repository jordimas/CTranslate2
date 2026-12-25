from types import SimpleNamespace

import numpy as np
import pytest

from ctranslate2.converters.transformers import _get_awq_quantization_type
from ctranslate2.converters.utils import fuse_linear_prequant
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
        projection.weight = np.full(weight_shape, index, dtype=np.int32)
        projection.weight_scale = np.full(scale_shape, index + 1, dtype=np.float16)
        projection.weight_zero = np.full(zero_shape, index + 2, dtype=np.int32)

    projections[0].bias = np.arange(32, dtype=np.float16)
    projections[2].bias = -np.arange(16, dtype=np.float16)

    fused = LinearSpec()
    fuse_linear_prequant(fused, projections, axis)

    expected = np.concatenate(
        [projections[0].bias, np.zeros(16, dtype=np.float16), projections[2].bias]
    )
    np.testing.assert_array_equal(fused.bias, expected, strict=True)
