# SPDX-License-Identifier: Apache-2.0
"""t4sparse for PyTorch: training support for the sparse convolution library.

    from t4sparse.torch import SubMConv3d, SparseTensor, convert, to_spconv

The library's kernels as differentiable PyTorch layers, with fp32 accumulation
under ``torch.autocast``; ``torch.onnx.export`` writes the TensorRT plugin's
nodes. :mod:`t4sparse.torch.compat` converts models from and to spconv; its
converters are re-exported here.
"""

from . import compat
from ._ops import (
    Rulebook,
    conv_reference,
    has_kernel,
    has_weight_grad_kernel,
    padded_widths,
    rulebook_for,
    subm_conv,
)
from .compat import convert, to_spconv
from .modules import SparseTensor, SubMConv3d

__all__ = [
    "Rulebook",
    "SparseTensor",
    "SubMConv3d",
    "compat",
    "conv_reference",
    "convert",
    "has_kernel",
    "has_weight_grad_kernel",
    "padded_widths",
    "rulebook_for",
    "subm_conv",
    "to_spconv",
]
