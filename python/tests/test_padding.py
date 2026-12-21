# SPDX-License-Identifier: Apache-2.0
"""Layers whose widths divide no tile run zero-padded on the kernels; only what
no kernel can run at all reaches the reference, and says so once."""

from __future__ import annotations

import pytest
import torch

import t4sparse.torch as rt
from t4sparse.torch._ops import conv_reference
from test_torch import rel_err, sparse_points

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEV = torch.device("cuda")


def test_padded_widths_are_the_smallest_tile_multiples_both_kernels_take():
    assert rt.padded_widths(64, 64, 3, torch.float16) == (64, 64)
    assert rt.padded_widths(4, 32, 3, torch.bfloat16) == (32, 32)
    assert rt.padded_widths(48, 96, 3, torch.float16) == (64, 96)
    assert rt.padded_widths(100, 7, (3, 3, 3), torch.bfloat16) == (128, 32)
    assert rt.padded_widths(64, 64, 3, torch.float32) is None, "no fp32 kernels"
    for ci, co in [(32, 32), (64, 96), (128, 32)]:
        assert rt.has_kernel(ci, co, 3, torch.float16) and rt.has_weight_grad_kernel(
            ci, co, torch.float16
        )


@pytest.mark.parametrize(
    "c_in,c_out", [(4, 32), (48, 48), (100, 7)], ids=["4->32", "48->48", "100->7"]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["f16", "bf16"])
def test_padded_layer_matches_the_reference_forward_and_backward(c_in, c_out, dtype):
    torch.manual_seed(0)
    idx = sparse_points(8000)
    feats = torch.randn(idx.shape[0], c_in, device=DEV, dtype=dtype, requires_grad=True)
    conv = rt.SubMConv3d(c_in, c_out, 3, bias=True, indice_key="p").to(DEV).to(dtype)
    y = conv(rt.SparseTensor(feats, idx, (64, 64, 16), 2)).features
    assert y.shape == (idx.shape[0], c_out) and y.dtype == dtype
    grad_out = torch.randn_like(y)
    gi, gw, gb = torch.autograd.grad(y, (feats, conv.weight, conv.bias), grad_out)
    assert gw.shape == conv.weight.shape and gb.shape == (c_out,)

    rb = rt.rulebook_for(rt.SparseTensor(feats, idx, (64, 64, 16), 2), None, 3)
    f32, w32 = (
        feats.detach().float().requires_grad_(True),
        conv.weight.detach().float().requires_grad_(True),
    )
    y_ref = conv_reference(f32, w32, rb) + conv.bias.float()
    gi_ref, gw_ref = torch.autograd.grad(y_ref, (f32, w32), grad_out.float())
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert rel_err(y, y_ref) < tol and rel_err(gi, gi_ref) < tol and rel_err(gw, gw_ref) < tol
    assert rel_err(gb, grad_out.float().sum(0)) < tol


def test_four_input_channels_narrow_under_autocast_like_every_other_layer():
    """c_in = 4 divides no tile; under autocast it is padded to 32 and runs on
    the bf16 kernel, as the same layer would on spconv, with fp32 master gradients."""
    idx = sparse_points(3000)
    x = rt.SparseTensor(torch.randn(idx.shape[0], 4, device=DEV), idx, (64, 64, 16), 2)
    conv = rt.SubMConv3d(4, 32, 3, bias=False).to(DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = conv(x)
    assert y.features.dtype == torch.bfloat16
    y.features.float().sum().backward()
    assert conv.weight.grad.dtype == torch.float32 and torch.isfinite(conv.weight.grad).all()
    ref = conv_reference(x.features, conv.weight, rt.rulebook_for(x, None, 3))
    assert rel_err(y.features, ref) < 2e-2


def test_fp32_outside_autocast_takes_the_reference_and_warns_once():
    idx = sparse_points(3000)
    x = rt.SparseTensor(torch.randn(idx.shape[0], 64, device=DEV), idx, (64, 64, 16), 2)
    conv = rt.SubMConv3d(64, 64, 3, bias=False, indice_key="w").to(DEV)
    with pytest.warns(
        UserWarning, match=r"64->64 .* float32 runs through the plain-PyTorch reference"
    ):
        y = conv(x)
    assert y.features.dtype == torch.float32
    assert torch.equal(
        y.features, conv_reference(x.features, conv.weight, rt.rulebook_for(x, None, 3))
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        conv(x)  # the same shape warns once, not per forward


def test_a_layer_kept_in_fp32_on_purpose():
    """Disabling autocast around a layer is the way to keep inputs that must not
    be narrowed in fp32; the reference path runs, in fp32, with its one warning."""
    idx = sparse_points(3000)
    x = rt.SparseTensor(torch.randn(idx.shape[0], 4, device=DEV), idx, (64, 64, 16), 2)
    conv = rt.SubMConv3d(4, 32, 3, bias=False, indice_key="k4").to(DEV)
    with (
        torch.autocast("cuda", dtype=torch.bfloat16),
        torch.autocast("cuda", enabled=False),
        pytest.warns(UserWarning, match="4->32"),
    ):
        y = conv(x)
    assert y.features.dtype == torch.float32
    assert torch.equal(
        y.features, conv_reference(x.features, conv.weight, rt.rulebook_for(x, None, 3))
    )
