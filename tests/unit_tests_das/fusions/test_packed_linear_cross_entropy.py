# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare the compact BF16 projection and gradients with an FP32 reference."""

import pytest
import torch
from torch.nn import functional as F


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="Requires an HCU")
@pytest.mark.parametrize(("vocab", "all_ignored"), [(2176, False), (2176, True), (33024, False)])
def test_packed_linear_cross_entropy(vocab: int, all_ignored: bool) -> None:
    """Cover partial vocabulary/row tiles, masked labels and the empty case."""
    pytest.importorskip("tilelang")
    from hcu_megatron.core.fusions.packed_linear_cross_entropy import packed_linear_cross_entropy

    torch.manual_seed(13)
    x = torch.randn(157, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(vocab, 256, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_()
    labels = torch.randint(w.size(0), (x.size(0),), device="cuda")
    labels[:: 1 if all_ignored else 7] = -100
    if not all_ignored:
        # Pin targets on both sides of the 32K backward slice boundary.
        labels[1] = vocab - 1
        if vocab > 32768:
            labels[2:4] = torch.tensor([32767, 32768], device=x.device)
    ref = F.cross_entropy(F.linear(x.float(), w.float()), labels, reduction="sum")
    out = packed_linear_cross_entropy(x, w, labels)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    for actual, expected in zip(torch.autograd.grad(out * 0.25, (x, w)), torch.autograd.grad(ref * 0.25, (x, w))):
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.002)
