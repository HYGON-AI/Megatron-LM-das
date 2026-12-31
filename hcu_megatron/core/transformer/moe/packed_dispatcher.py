# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Dropless expert-parallel dispatch with inverse gathers in backward."""

import torch
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from torch import Tensor


class _Gather(torch.autograd.Function):
    """Gather a bijection of slots, possibly expanding a token to several slots."""

    @staticmethod
    def forward(ctx, values: Tensor, order: Tensor, inverse: Tensor, repeats: int) -> Tensor:
        ctx.save_for_backward(inverse)
        ctx.repeats = repeats
        if repeats != 1:
            order = order.div(repeats, rounding_mode="floor")
        return values.index_select(0, order)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None, None, None]:
        (inverse,) = ctx.saved_tensors
        restored = grad.index_select(0, inverse)
        if ctx.repeats != 1:
            restored = restored.unflatten(0, (-1, ctx.repeats)).sum(1)
        return restored, None, None, None


def _inverse(order: Tensor) -> Tensor:
    return torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))


def _dispatch(tokens: Tensor, mask: Tensor, probs: Tensor, topk: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # nonzero is token-major. A stable expert sort retains token order within each expert.
    token, expert = mask.nonzero(as_tuple=True)
    expected = torch.arange(tokens.size(0), device=token.device).unsqueeze(1)
    if token.numel() != tokens.size(0) * topk or not torch.equal(token.view(-1, topk), expected.expand(-1, topk)):
        raise ValueError("Inverse dispatch requires a fixed number of slots per token")
    order = expert.argsort(stable=True)
    inverse = _inverse(order)
    hidden = _Gather.apply(tokens, order, inverse, topk)
    weights = _Gather.apply(probs[token, expert], order, inverse, 1)
    return hidden, weights, order, inverse


def _chunk_order(sizes: Tensor, chunks: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor]:
    # The dispatcher has already copied split sizes to the CPU. Compute one displacement
    # per chunk there, then expand on device without synchronizing for the output size.
    sizes = sizes.long()
    chunks = chunks.to(device=sizes.device, dtype=torch.long)
    target = sizes[chunks]
    shifts = (sizes.cumsum(0) - sizes)[chunks] - (target.cumsum(0) - target)
    order = torch.arange(tokens.size(0), device=tokens.device) + torch.repeat_interleave(
        shifts.to(tokens.device), target.to(tokens.device), output_size=tokens.size(0)
    )
    return order, _inverse(order)


class PackedAllToAllDispatcher(MoEAlltoAllTokenDispatcher):
    """Specialize the two local permutations for fixed top-k, expert TP=1 training.

    Inherit the process groups, asynchronous metadata copies and all-to-all collectives
    from Core. Only the explicitly selected MoE layers use this dispatcher.
    """

    def dispatch_preprocess(self, hidden_states: Tensor, routing_map: Tensor, probs: Tensor) -> tuple[Tensor, Tensor]:
        """Pack tokens and differentiable routing probabilities in expert order."""
        if (
            self.tp_size != 1
            or self.num_local_experts <= 1
            or self.shared_experts is not None
            or getattr(self.config, "moe_shared_expert_overlap", False)
            or self.config.moe_expert_capacity_factor is not None
            or self.drop_and_pad
            or self.config.moe_permute_fusion
            or self.config.moe_router_padding_for_quantization
            or getattr(self.config, "batch_invariant_mode", False)
            or getattr(self.config, "moe_ep_invariant_combine", False)
        ):
            raise ValueError("Packed dispatch requires dropless, unfused all-to-all without TP or shared overlap")
        self.hidden_shape = hidden_states.shape
        self.routing_map = routing_map
        self.probs = probs
        self.tokens_per_expert = self._maybe_dtoh_and_synchronize("before_permutation_1", self.preprocess(routing_map))
        tokens = hidden_states.view(-1, self.hidden_shape[-1])
        x, weights, self._order, self._inverse = _dispatch(tokens, routing_map, probs, self.config.moe_router_topk)
        return x, weights

    def dispatch_postprocess(self, global_input_tokens: Tensor, global_probs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Group received rows by local expert and retain the reverse mapping."""
        counts = self._maybe_dtoh_and_synchronize("before_permutation_2", self.tokens_per_expert)
        order, inverse = _chunk_order(
            self.num_global_tokens_per_local_expert.ravel(), self.sort_input_by_local_experts, global_input_tokens
        )
        self._local_order, self._local_inverse = order, inverse
        tokens = _Gather.apply(global_input_tokens, order, inverse, 1)
        probs = _Gather.apply(global_probs, order, inverse, 1)
        counts = self._maybe_dtoh_and_synchronize("before_finish", counts)
        self.tokens_per_expert = None
        return tokens, counts, probs

    def combine_preprocess(self, hidden_states: Tensor) -> Tensor:
        """Restore source-rank order before the return all-to-all."""
        return _Gather.apply(hidden_states, self._local_inverse, self._local_order, 1)

    def combine_postprocess(self, permutated_local_input_tokens: Tensor) -> Tensor:
        """Sum the already weighted expert outputs for each token."""
        slots = _Gather.apply(permutated_local_input_tokens, self._inverse, self._order, 1)
        self.probs = None
        return slots.unflatten(0, (-1, self.config.moe_router_topk)).sum(1).view(self.hidden_shape)
