# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Test both permutation stages against an explicit gather and scatter."""

from types import SimpleNamespace

import pytest
import torch

from hcu_megatron.core.transformer.moe.packed_dispatcher import PackedAllToAllDispatcher, _dispatch


@pytest.mark.parametrize("num_tokens, topk", [(1, 1), (17, 3), (57, 8)])
def test_dispatch_round_trip(num_tokens: int, topk: int) -> None:
    """Use a loopback collective with unequal and empty expert splits."""
    generator = torch.Generator().manual_seed(42)
    scores = torch.rand(num_tokens, 16, dtype=torch.double, generator=generator, requires_grad=True)
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, scores[:, :13].topk(topk).indices, True)
    hidden = torch.randn(num_tokens, 1, 11, dtype=torch.double, generator=generator, requires_grad=True)
    # Substitute only the collective metadata, leaving all four transformations intact.
    dispatcher = object.__new__(PackedAllToAllDispatcher)
    dispatcher.config = SimpleNamespace(
        moe_router_topk=topk,
        moe_expert_capacity_factor=None,
        moe_permute_fusion=False,
        moe_router_padding_for_quantization=False,
    )
    dispatcher.num_local_experts, dispatcher.tp_size = 4, 1
    dispatcher.shared_experts, dispatcher.drop_and_pad = None, False
    sizes = mask.long().sum(0).view(4, 4)
    dispatcher.num_global_tokens_per_local_expert = sizes
    dispatcher.sort_input_by_local_experts = torch.arange(16).view(4, 4).T.flatten()
    dispatcher.preprocess = lambda _: sizes.sum(0)
    dispatcher._maybe_dtoh_and_synchronize = lambda point, count: count

    x, probs = dispatcher.dispatch_preprocess(hidden, mask, scores)
    expert, token = mask.T.nonzero(as_tuple=True)
    torch.testing.assert_close(x, hidden[token, 0])
    torch.testing.assert_close(probs, scores[token, expert])
    local, counts, weights = dispatcher.dispatch_postprocess(x, probs)
    torch.testing.assert_close(counts, sizes.sum(0))
    grouped = (expert % 4).argsort(stable=True)
    torch.testing.assert_close(local, hidden[token[grouped], 0])
    torch.testing.assert_close(weights, scores[token[grouped], expert[grouped]])
    output = dispatcher.combine_postprocess(dispatcher.combine_preprocess(local.sin() * weights[:, None]))
    reference = torch.zeros_like(hidden).index_add(0, token, hidden[token].sin() * scores[token, expert, None, None])
    torch.testing.assert_close(output, reference)
    grad = torch.randn(output.shape, dtype=output.dtype, generator=generator)
    torch.testing.assert_close(
        torch.autograd.grad(output, (hidden, scores), grad), torch.autograd.grad(reference, (hidden, scores), grad)
    )


def test_reject_uneven_fanout() -> None:
    """The total slot count alone does not imply a fixed fanout."""
    mask = torch.tensor([[True, True], [False, False]])
    with pytest.raises(ValueError, match="slots per token"):
        _dispatch(torch.randn(2, 4), mask, mask.float(), topk=1)
