# SPDX-License-Identifier: Apache-2.0
"""The training path, held to the plain-PyTorch reference and to spconv.

The reference (`conv_reference`) is gather-and-matmul over the same rulebook,
so its autograd gradients are the exact gradients of the function the kernels
compute; the kernels and the hand-written backward must agree with it to
16-bit rounding. spconv is the external check that the function itself is the
one the model was trained with.
"""

from __future__ import annotations

import math

import pytest
import torch

import t4sparse.torch as rt
from t4sparse.torch._ops import conv_reference, weight_grad_reference

try:
    import spconv.pytorch as spconv
except ImportError:  # pragma: no cover
    spconv = None

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEV = torch.device("cuda")


def sparse_points(n: int, shape=(64, 64, 16), batch: int = 2, seed: int = 0) -> torch.Tensor:
    """Distinct voxel coordinates, [n, 4] int32, batch index first."""
    g = torch.Generator().manual_seed(seed)
    per = n // batch
    rows = []
    for b in range(batch):
        lin = torch.randperm(math.prod(shape), generator=g)[:per]
        z, rem = lin // (shape[1] * shape[2]), lin % (shape[1] * shape[2])
        y, x = rem // shape[2], rem % shape[2]
        rows.append(torch.stack([torch.full_like(lin, b), z, y, x], 1))
    return torch.cat(rows).int().to(DEV)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6)).item()


@pytest.fixture(params=[torch.float16, torch.bfloat16], ids=["f16", "bf16"])
def dtype(request):
    return request.param


@pytest.fixture(params=[(64, 64), (32, 128)], ids=["64->64", "32->128"])
def channels(request):
    return request.param


def make_case(dtype, c_in, c_out, n=20000, shape=(64, 64, 16), k=3):
    torch.manual_seed(1)
    idx = sparse_points(n, shape)
    rb = rt.Rulebook.build(idx, shape, 2, k)
    feats = torch.randn(idx.shape[0], c_in, device=DEV).to(dtype)
    w = (torch.randn(c_out, k, k, k, c_in, device=DEV) / math.sqrt(k**3 * c_in)).to(dtype)
    return rb, feats, w


def test_forward_matches_reference(dtype, channels):
    rb, feats, w = make_case(dtype, *channels)
    got = rt.subm_conv(feats, w, None, rb)
    ref = conv_reference(feats.float(), w.float(), rb)
    assert got.dtype == dtype
    assert rel_err(got, ref) < (2e-2 if dtype is torch.bfloat16 else 4e-3)


def test_backward_matches_reference(dtype, channels):
    rb, feats, w = make_case(dtype, *channels)
    feats.requires_grad_(True)
    w.requires_grad_(True)
    grad_out = torch.randn(feats.shape[0], w.shape[0], device=DEV).to(dtype)

    out = rt.subm_conv(feats, w, None, rb)
    gi, gw = torch.autograd.grad(out, (feats, w), grad_out)

    f32, w32 = feats.detach().float().requires_grad_(True), w.detach().float().requires_grad_(True)
    ref = conv_reference(f32, w32, rb)
    ri, rw = torch.autograd.grad(ref, (f32, w32), grad_out.float())

    tol = 2e-2 if dtype is torch.bfloat16 else 4e-3
    assert gi.dtype == dtype and gw.dtype == dtype
    assert rel_err(gi, ri) < tol, "input gradient"
    assert rel_err(gw, rw) < tol, "weight gradient"


def test_weight_grad_glue_is_the_reference_gradient():
    rb, feats, w = make_case(torch.float32, 32, 64, n=5000)
    grad_out = torch.randn(feats.shape[0], 64, device=DEV)
    w.requires_grad_(True)
    (rw,) = torch.autograd.grad(conv_reference(feats, w, rb), w, grad_out)
    gw = weight_grad_reference(feats, grad_out, rb).view_as(w)
    assert rel_err(gw, rw) < 1e-5


@pytest.mark.parametrize(
    "channels",
    [(32, 32), (64, 64), (128, 128), (32, 128), (256, 64), (512, 512)],
    ids=lambda c: f"{c[0]}->{c[1]}",
)
@pytest.mark.parametrize("split", [0, 1], ids=["split_auto", "split_1"])
def test_weight_grad_kernel_is_the_reference_gradient(dtype, channels, split):
    """The library's kernel against the exact gradient of the same 16-bit values
    in fp32: both accumulate in fp32, so only summation order separates them."""
    from t4sparse.torch import _native

    c_in, c_out = channels
    rb, feats, w = make_case(dtype, c_in, c_out, n=8000)
    grad_out = torch.randn(feats.shape[0], c_out, device=DEV).to(dtype)
    w32 = w.float().requires_grad_(True)
    (rw,) = torch.autograd.grad(conv_reference(feats.float(), w32, rb), w32, grad_out.float())
    gw = _native.weight_grad(feats, grad_out, *rb.tensors, split, -1)
    assert gw.dtype == torch.float32 and gw.shape == (c_out, rb.kernel_volume, c_in)
    assert rel_err(gw.view_as(rw), rw) < 1e-4
    if split == 1:  # one part per tap: the reduction is serial and reproducible
        again = _native.weight_grad(feats, grad_out, *rb.tensors, split, -1)
        assert torch.equal(gw, again)


def test_amp_weight_gradient_is_never_rounded_to_16_bits(dtype):
    """Under autocast the master weight's gradient is the kernel's fp32 result
    itself, not a 16-bit tensor widened back -- so it carries more than 16-bit
    precision. Checked against the exact fp32 gradient of the 16-bit operands."""
    rb, feats, w = make_case(dtype, 64, 64, n=8000)
    master = w.float().requires_grad_(True)
    grad_out = torch.randn(feats.shape[0], 64, device=DEV).to(dtype)
    with torch.autocast("cuda", dtype=dtype):
        out = rt.subm_conv(feats.float(), master, None, rb)
    (gw,) = torch.autograd.grad(out, master, grad_out)
    w32 = w.float().requires_grad_(True)
    (rw,) = torch.autograd.grad(conv_reference(feats.float(), w32, rb), w32, grad_out.float())
    assert gw.dtype == torch.float32
    assert rel_err(gw, rw) < 1e-4, "fp32 all the way"
    assert rel_err(gw.to(dtype).float(), rw) > rel_err(gw, rw), "16-bit rounding would show"


def test_amp_gives_fp32_master_gradients(dtype):
    """fp32 parameters, 16-bit compute, fp32 gradients, no NaN."""
    idx = sparse_points(20000)
    x = rt.SparseTensor(torch.randn(idx.shape[0], 64, device=DEV), idx, (64, 64, 16), 2)
    conv = rt.SubMConv3d(64, 64, 3, bias=True, indice_key="s0").to(DEV)
    with torch.autocast("cuda", dtype=dtype):
        y = conv(x)
        assert y.features.dtype == dtype
        loss = y.features.float().square().mean()
    loss.backward()
    assert conv.weight.grad.dtype == torch.float32 and conv.bias.grad.dtype == torch.float32
    assert torch.isfinite(conv.weight.grad).all() and torch.isfinite(conv.bias.grad).all()
    assert "s0" in y.indice_dict, "the rulebook is cached on the tensor under the indice key"


def test_refuses_a_cache_slot_another_library_filled():
    """spconv keeps its index pairs under the same key; neither side can read the
    other's object, so the key is refused instead of silently overwritten."""
    idx = sparse_points(2000)
    x = rt.SparseTensor(
        torch.randn(idx.shape[0], 32, device=DEV),
        idx,
        (64, 64, 16),
        2,
        indice_dict={"k0": object()},
    )
    conv = rt.SubMConv3d(32, 32, 3, indice_key="k0").to(DEV)
    with pytest.raises(TypeError, match="indice_key 'k0' holds a builtins.object"):
        conv(x)
    fresh = rt.SparseTensor(x.features, idx, (64, 64, 16), 2)
    assert conv(fresh).features.shape == (2000, 32)


def test_empty_input():
    idx = torch.empty(0, 4, dtype=torch.int32, device=DEV)
    x = rt.SparseTensor(torch.empty(0, 32, device=DEV), idx, (64, 64, 16), 1)
    y = rt.SubMConv3d(32, 64).to(DEV)(x)
    assert y.features.shape == (0, 64)


@pytest.mark.skipif(spconv is None, reason="spconv not installed")
def test_matches_spconv_forward_and_backward():
    """spconv's Native algorithm on the CPU in fp32 against the fp16 kernels on the
    GPU; the CPU path does not depend on spconv's GPU architecture support."""
    from spconv.core import ConvAlgo

    n, c, k, shape = 6000, 64, 3, [32, 32, 16]
    idx = sparse_points(n, shape)
    ref = spconv.SubMConv3d(c, c, k, bias=True, indice_key="s", algo=ConvAlgo.Native)
    ours = rt.convert(torch.nn.Sequential(spconv.SubMConv3d(c, c, k, bias=True, indice_key="s")))[0]
    assert isinstance(ours, rt.SubMConv3d)
    ours.load_state_dict(ref.state_dict())  # same KRSC layout, same names
    ours.to(DEV).half()

    feats = torch.randn(n, c)
    grad_out = torch.randn(n, c)
    x_ref = spconv.SparseConvTensor(feats.clone().requires_grad_(True), idx.cpu(), shape, 2)
    y_ref = ref(x_ref)
    gi_ref, gw_ref = torch.autograd.grad(y_ref.features, (x_ref.features, ref.weight), grad_out)

    f16 = feats.to(DEV).half().requires_grad_(True)
    x = spconv.SparseConvTensor(f16, idx, shape, 2)  # spconv's container works too
    y = ours(x)
    gi, gw = torch.autograd.grad(y.features, (f16, ours.weight), grad_out.to(DEV).half())

    assert rel_err(y.features.cpu(), y_ref.features) < 5e-3
    assert rel_err(gi.cpu(), gi_ref) < 5e-3
    assert rel_err(gw.cpu(), gw_ref) < 5e-3
