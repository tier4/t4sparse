# SPDX-License-Identifier: Apache-2.0
"""The spconv face of the package: constructor, attributes, and both converters.

Everything here that does not need a kernel runs on the CPU, so the interface
is checked wherever the package imports; the spconv round trips skip without
spconv.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import t4sparse.torch as rt
from t4sparse.torch import compat

try:
    import spconv.pytorch as spconv
except ImportError:  # pragma: no cover
    spconv = None

needs_spconv = pytest.mark.skipif(spconv is None, reason="spconv not installed")


def test_constructor_takes_spconv_arguments_and_exposes_its_attributes():
    m = rt.SubMConv3d(
        4,
        8,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        indice_key="k0",
        algo=None,
        fp32_accum=True,
        name="l0",
    )
    assert (m.in_channels, m.out_channels) == (4, 8)
    assert m.kernel_size == (3, 3, 3)
    assert m.stride == (1, 1, 1) and m.padding == (0, 0, 0) and m.dilation == (1, 1, 1)
    assert m.groups == 1 and m.subm and not m.transposed and not m.inverse
    assert m.output_padding == (0, 0, 0) and m.ndim == 3
    assert m.indice_key == "k0" and m.fp32_accum is True and m.name == "l0"
    assert m.weight_shape == [8, 3, 3, 3, 4] and m.bias.shape == (8,)
    # the triples also take spconv's list and tuple spellings
    assert rt.SubMConv3d(4, 8, (3, 3, 3), [1, 1, 1], (0, 0, 0)).stride == (1, 1, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stride": 2},
        {"stride": (1, 1, 2)},
        {"padding": 1},
        {"padding": [0, 1, 0]},
        {"dilation": 2},
        {"groups": 2},
    ],
    ids=lambda kw: "=".join(map(str, next(iter(kw.items())))),
)
def test_unsupported_geometry_is_rejected_at_construction(kwargs):
    with pytest.raises(NotImplementedError, match=next(iter(kwargs))):
        rt.SubMConv3d(32, 32, 3, **kwargs)


def test_unknown_keywords_are_rejected():
    with pytest.raises(TypeError):
        rt.SubMConv3d(32, 32, 3, output_padding=1)
    with pytest.raises(TypeError):
        rt.SparseTensor(
            torch.zeros(0, 4), torch.zeros(0, 4, dtype=torch.int32), [4, 4, 4], 1, benchmark=True
        )


def test_sparse_tensor_keeps_spconv_positional_order():
    x = rt.SparseTensor(torch.zeros(3, 4), torch.zeros(3, 4, dtype=torch.int32), [8, 8, 8], 2)
    y = x.replace_feature(torch.ones(3, 5))
    assert y.features.shape == (3, 5) and y.indice_dict is x.indice_dict
    assert compat.SparseConvTensor is rt.SparseTensor


def test_top_level_re_exports():
    assert rt.convert is compat.convert and rt.to_spconv is compat.to_spconv
    assert rt.compat is compat


@needs_spconv
def test_round_trip_shares_parameters_and_arguments():
    theirs = spconv.SubMConv3d(16, 32, 3, bias=True, indice_key="a", name="l1")
    model = nn.Sequential(nn.Linear(4, 16), theirs)
    assert rt.convert(model) is model
    ours = model[1]
    assert isinstance(ours, rt.SubMConv3d)
    assert ours.weight is theirs.weight and ours.bias is theirs.bias
    assert ours.indice_key == "a" and ours.name == "l1"
    assert ours.state_dict().keys() == theirs.state_dict().keys()

    assert rt.to_spconv(model) is model
    back = model[1]
    assert isinstance(back, spconv.SubMConv3d) and not isinstance(back, rt.SubMConv3d)
    assert back.weight is theirs.weight and back.bias is theirs.bias
    assert back.indice_key == "a" and back.name == "l1" and list(back.kernel_size) == [3, 3, 3]
    assert compat.is_spconv_subm_conv(back) and not compat.is_spconv_subm_conv(ours)


@needs_spconv
def test_convert_refuses_layers_the_library_lacks():
    model = nn.Sequential(
        spconv.SubMConv3d(16, 16, 3, indice_key="a"),
        spconv.SparseConv3d(16, 32, 3, stride=2, indice_key="down"),
    )
    with pytest.raises(NotImplementedError, match="SparseConv3d"):
        rt.convert(model)
    with pytest.raises(NotImplementedError, match="padding"):
        rt.convert(nn.Sequential(spconv.SubMConv3d(16, 16, 3, padding=1, indice_key="p")))


@needs_spconv
def test_convert_can_skip_with_a_warning():
    model = nn.Sequential(
        spconv.SubMConv3d(16, 16, 3, indice_key="a"),
        spconv.SparseConv3d(16, 32, 3, stride=2, indice_key="down"),
    )
    with pytest.warns(UserWarning, match="'1'.*SparseConv3d"):
        rt.convert(model, on_unsupported="skip")
    assert isinstance(model[0], rt.SubMConv3d) and isinstance(model[1], spconv.SparseConv3d)
    with pytest.raises(ValueError):
        rt.convert(model, on_unsupported="ignore")


@needs_spconv
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_layer_sent_back_to_spconv_computes_the_same_convolution():
    """The spconv layer built by to_spconv (CPU, native algorithm) agrees with
    the t4sparse layer it was built from (GPU, fp16 kernel)."""
    import copy

    from spconv.core import ConvAlgo
    from test_torch import rel_err, sparse_points

    n, c, shape = 4000, 32, [32, 32, 16]
    idx = sparse_points(n, shape)
    ours = rt.SubMConv3d(c, c, 3, bias=True, indice_key="s")
    theirs = compat.to_spconv_layer(ours, algo=ConvAlgo.Native)  # shares the parameters
    ours = copy.deepcopy(ours).cuda().half()
    feats = torch.randn(idx.shape[0], c)
    y_ref = theirs(spconv.SparseConvTensor(feats, idx.cpu(), shape, 2)).features
    x = rt.SparseTensor(feats.cuda().half(), idx, shape, 2)
    with torch.no_grad():
        y = ours(x).features
    assert rel_err(y.cpu(), y_ref) < 5e-3
