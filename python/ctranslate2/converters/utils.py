import numpy as np


def _bias_zeros(reference_bias, size):
    if isinstance(reference_bias, np.ndarray):
        return np.zeros([size], dtype=reference_bias.dtype)
    return reference_bias.new_zeros((size,))


def fuse_linear(spec, layers):
    if not layers:
        raise ValueError("Cannot fuse linear layers: at least one layer is required")

    awq_axis = layers[0]._awq_output_axis
    if any(layer._awq_output_axis != awq_axis for layer in layers):
        raise ValueError("Cannot fuse linear layers with different weight layouts")
    if awq_axis is not None:
        fuse_linear_prequant(spec, layers, awq_axis)
        return

    if isinstance(layers[0].weight, np.ndarray):
        concatenate = np.concatenate
    else:
        import torch

        concatenate = torch.cat

    spec.weight = concatenate([layer.weight for layer in layers])

    reference_bias = None
    for layer in layers:
        if layer.has_bias():
            reference_bias = layer.bias
            break

    if reference_bias is not None:
        spec.bias = concatenate(
            [
                (
                    layer.bias
                    if layer.has_bias()
                    else _bias_zeros(reference_bias, layer.weight.shape[0])
                )
                for layer in layers
            ]
        )


def fuse_linear_prequant(spec, layers, axis):
    if not layers:
        raise ValueError("Cannot fuse linear layers: at least one layer is required")
    spec._awq_output_axis = axis
    params = ["weight", "weight_scale", "weight_zero"]
    if isinstance(layers[0].weight, np.ndarray):
        concatenate = np.concatenate
    else:
        import torch

        concatenate = torch.cat

    for param in params:
        setattr(
            spec,
            param,
            concatenate([getattr(layer, param) for layer in layers], axis=axis),
        )

    reference_bias = None
    for layer in layers:
        if layer.has_bias():
            reference_bias = layer.bias
            break

    if reference_bias is not None:
        # Pre-quantized AWQ layers store the output features on the fused axis
        # (weight_scale has shape [in // group, out] for GEMM and [out, ...] for GEMV).
        spec.bias = concatenate(
            [
                (
                    layer.bias
                    if layer.has_bias()
                    else _bias_zeros(reference_bias, layer.weight_scale.shape[axis])
                )
                for layer in layers
            ]
        )


def split_linear(spec, layers, groups=1):
    """Split equal-width projections, optionally interleaved in output groups."""
    if not layers or groups < 1:
        raise ValueError("Linear split requires destinations and a positive group count")

    def split(tensor, axis):
        rows = tensor.swapaxes(0, axis)
        block_count = groups * len(layers)
        if rows.shape[0] % block_count:
            raise ValueError("Linear split must align with the packed output axis")
        width = rows.shape[0] // block_count
        trailing_shape = rows.shape[1:]
        blocks = rows.reshape(groups, len(layers), width, *trailing_shape)
        return [
            blocks[:, index]
            .reshape(groups * width, *trailing_shape)
            .swapaxes(0, axis)
            for index in range(len(layers))
        ]

    awq_axis = spec._awq_output_axis
    axis = 0 if awq_axis is None else awq_axis
    params = (
        ("weight",) if awq_axis is None else ("weight", "weight_scale", "weight_zero")
    )
    for param in params:
        for layer, part in zip(layers, split(getattr(spec, param), axis)):
            setattr(layer, param, part)
            layer._awq_output_axis = awq_axis

    if spec.has_bias():
        for layer, bias in zip(layers, split(spec.bias, 0)):
            layer.bias = bias


def permute_for_sliced_rotary(weight, num_heads, rotary_dim=None):
    """Permutes the weight to use the sliced rotary implementation."""
    if rotary_dim is not None:
        weight = weight.reshape(num_heads, weight.shape[0] // num_heads, -1)

        rotary_weight = weight[:, :rotary_dim]
        rotary_weight = permute_for_sliced_rotary(
            rotary_weight.reshape(num_heads * rotary_dim, -1), num_heads
        ).reshape(num_heads, rotary_dim, -1)

        weight[:, :rotary_dim] = rotary_weight

        return weight.reshape(-1, weight.shape[-1])

    return (
        weight.reshape(num_heads, weight.shape[0] // num_heads // 2, 2, weight.shape[1])
        .swapaxes(1, 2)
        .reshape(weight.shape[0], weight.shape[1])
    )


def smooth_activation(layer_norm, linear, activation_scales):
    """Applies the activation smoothing technique described in
    https://github.com/mit-han-lab/smoothquant.
    """
    if not isinstance(linear.weight, np.ndarray):
        linear_weight = linear.weight.numpy()
        activation_scales = activation_scales.numpy()
    else:
        linear_weight = linear.weight

    weight_scales = np.amax(np.absolute(linear_weight), axis=0)
    weight_scales = np.maximum(weight_scales, 1e-5)

    activation_scales = activation_scales.astype(weight_scales.dtype)

    scales = np.sqrt(activation_scales / weight_scales)
    scales = np.maximum(scales, 1e-5)

    if not isinstance(linear.weight, np.ndarray):
        import torch

        scales = torch.from_numpy(scales)

    layer_norm.gamma /= scales
    layer_norm.beta /= scales

    linear.weight *= scales.reshape(1, -1)


def raise_unsupported(reasons):
    message = (
        "The model you are trying to convert is not supported by CTranslate2. "
        "We identified the following reasons:\n"
    )
    for reason in reasons:
        message += "\n- " + reason
    raise ValueError(message)


class ConfigurationChecker:
    def __init__(self):
        self._unsupported_reasons = []

    def __call__(self, assert_condition, error_message):
        if not assert_condition:
            self._unsupported_reasons.append(error_message)

    def validate(self):
        if self._unsupported_reasons:
            raise_unsupported(self._unsupported_reasons)
