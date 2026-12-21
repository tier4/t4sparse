# SPDX-License-Identifier: Apache-2.0
"""t4sparse: submanifold sparse convolution for Blackwell, Thor and TensorRT.

This top-level package is framework-free and loads the C library lazily.
Training support for PyTorch lives in :mod:`t4sparse.torch`:

    from t4sparse.torch import SubMConv3d, SparseTensor, convert, to_spconv
"""

from ._native import kernel_names, mask_rows, pad_rows, weight_grad_kernel_names

__version__ = "0.2.0"

__all__ = ["__version__", "kernel_names", "mask_rows", "pad_rows", "weight_grad_kernel_names"]
