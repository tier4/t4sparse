# SPDX-License-Identifier: Apache-2.0
"""NVIDIA ModelOpt support: lets ``mtq.quantize`` quantize a SubMConv3d.

    import modelopt.torch.quantization as mtq
    from t4sparse.torch.modelopt import register_quant_modules

    register_quant_modules()
    model = mtq.quantize(model, mtq.INT8_DEFAULT_CFG, calibrate)

The export is ModelOpt's as for any other model, and :func:`t4sparse.onnx.fuse` takes
its Q/DQ graph.
"""

from __future__ import annotations

from typing import TypeVar

from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.nn import QuantInputBase, QuantLinearConvBase, QuantModuleRegistry
from modelopt.torch.quantization.utils import is_torch_export_mode

from .modules import SparseTensor, SubMConv3d

SparseTensorT = TypeVar("SparseTensorT", bound=SparseTensor)


def register_quant_modules() -> None:
    """Register this package's layers with ModelOpt's quantization.

    Afterwards ``mtq.quantize`` replaces every :class:`~t4sparse.torch.SubMConv3d`
    by a :class:`QuantSubMConv3d`. Calling it again does nothing.
    """
    if SubMConv3d not in QuantModuleRegistry:
        QuantModuleRegistry.register({SubMConv3d: "t4sparse.torch.SubMConv3d"})(QuantSubMConv3d)


class QuantSubMConv3d(QuantLinearConvBase):
    """Quantized as ``nn.Conv3d`` is: the features per tensor, the weights per output channel."""

    default_quant_desc_weight = tensor_quant.QUANT_DESC_8BIT_CONV3D_WEIGHT_PER_CHANNEL

    def forward(self, x: SparseTensorT) -> SparseTensorT:
        """Convolve with the features, weights and output passed through their quantizers.

        ModelOpt's base classes quantize a tensor argument and result; here the
        features are inside the sparse tensor, so this quantizes them itself.

        Args:
            x: The input, spconv's sparse tensor or this package's.

        Returns:
            The output, of the same class as ``x``.
        """
        x = x.replace_feature(self.input_quantizer(x.features))
        # Past QuantInputBase.forward, which would quantize ``x`` as a tensor.
        if is_torch_export_mode():
            # torch.export forbids the attribute quantize_weight() sets; the weight is
            # quantized in this mode anyway.
            output = super(QuantInputBase, self).forward(x)
        else:
            with self.quantize_weight():
                output = super(QuantInputBase, self).forward(x)
        return output.replace_feature(self.output_quantizer(output.features))
