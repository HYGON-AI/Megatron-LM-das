# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from importlib import import_module

import torch
import torch.distributed as dist
import torch.nn.functional as F


# Limit score tiles to 8 MiB in FP32 or twice as many elements in BF16/FP16.
_SCORE_ELEMENTS = 2 * 1024 * 1024


@lru_cache(maxsize=1)
def _load_vocab_kernels():
    try:
        return import_module(".vocab_kernels", __package__)
    except ImportError:
        return None


def _tile_shape(tokens, rows, width, elements):
    # Split vocabulary rows first so dWeight can reduce all tokens in a single GEMM.
    token_tile = tokens if tokens <= elements else max(1, elements // width)
    token_tile = max(1, token_tile)
    row_tile = max(1, min(rows, elements // token_tile))
    if row_tile >= 64 and row_tile < rows:
        row_tile -= row_tile % 64
    return token_tile, row_tile


def _reduce(tensor, groups, op):
    for group in groups:
        if group.size() > 1:
            dist.all_reduce(tensor, op=op, group=group)


class _ProjectedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, first_row, rows, groups, cache_logits=False):
        tokens, width = hidden.shape
        kernels = None
        if hidden.is_cuda and hidden.dtype in (torch.float16, torch.bfloat16) and 0 < rows <= 8192:
            kernels = _load_vocab_kernels()
        ctx.kernels = kernels
        elements = _SCORE_ELEMENTS * (2 if kernels is not None else 1)
        token_tile, row_tile = _tile_shape(tokens, rows, width, elements)
        saved_logits = None
        targets = labels - first_row
        shard_max = hidden.new_empty((tokens,), dtype=torch.float32)
        # Pack the exponential sum and target logit into a single SUM collective.
        stats = hidden.new_empty((2, tokens), dtype=torch.float32)
        if kernels is not None:
            batch = max(1, elements // rows)
            keep_tile = (cache_logits and any(ctx.needs_input_grad[:2])
                         and token_tile == tokens and row_tile == rows)
            for start in range(0, tokens, batch):
                tile = slice(start, start + batch)
                logits = F.linear(hidden[tile], weight[:rows])
                kernels.statistics(logits, targets[tile], shard_max[tile], stats[0, tile], stats[1, tile])
                if keep_tile:
                    saved_logits = logits
                del logits
        else:
            shard_max.fill_(-torch.inf)
            stats.zero_()
            for begin in range(0, rows, row_tile):
                end = min(rows, begin + row_tile)
                for start in range(0, tokens, token_tile):
                    tile = slice(start, start + token_tile)
                    logits = F.linear(hidden[tile], weight[begin:end]).float()
                    index = targets[tile] - begin
                    owned = (index >= 0) & (index < end - begin)
                    prediction = logits.gather(1, index.clamp(0, end - begin - 1)[:, None]).squeeze(1)
                    stats[1, tile].add_(prediction.masked_fill(~owned, 0))

                    maximum = logits.amax(dim=1)
                    if begin:
                        maximum = torch.maximum(shard_max[tile], maximum)
                    center = maximum.masked_fill(maximum == -torch.inf, 0)
                    if begin:
                        stats[0, tile].mul_((shard_max[tile] - center).exp_())
                    shard_max[tile] = maximum
                    stats[0, tile].add_(logits.sub_(center[:, None]).exp_().sum(dim=1))
                    del logits

        global_max = shard_max.clone()
        _reduce(global_max, groups, dist.ReduceOp.MAX)
        if kernels is not None:
            kernels.rescale_statistics(shard_max, global_max, targets, stats, rows)
        else:
            stats[0].mul_(shard_max.sub_(global_max).exp_())
            stats[1].sub_(global_max).masked_fill_((targets < 0) | (targets >= rows), 0)
        _reduce(stats, groups, dist.ReduceOp.SUM)
        ctx.save_for_backward(hidden, weight, targets, global_max, stats[0], saved_logits)
        ctx.rows = rows
        ctx.tiles = (token_tile, row_tile)
        return stats[0].log() - stats[1]

    @staticmethod
    def backward(ctx, upstream):
        # Recompute at the original projection precision.
        with torch.autocast(device_type=upstream.device.type, enabled=False):
            return _ProjectedCrossEntropy._gradients(ctx, upstream)

    @staticmethod
    def _gradients(ctx, upstream):
        hidden, weight, targets, maximum, denominator, saved_logits = ctx.saved_tensors
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        tokens, width = hidden.shape
        token_tile, row_tile = ctx.tiles
        grad_weight = torch.empty_like(weight) if need_weight else None
        if need_weight:
            grad_weight[ctx.rows if tokens else 0:].zero_()
        acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        grad_hidden = None
        if need_hidden:
            if 0 < ctx.rows <= 2 * row_tile:
                grad_hidden = torch.empty_like(hidden)
            else:
                hidden_dtype = acc_dtype if ctx.rows else hidden.dtype
                grad_hidden = hidden.new_zeros(hidden.shape, dtype=hidden_dtype)
        for begin in range(0, ctx.rows, row_tile):
            end = min(ctx.rows, begin + row_tile)
            shard = weight[begin:end]
            # Accumulate split token tiles before casting to the weight dtype.
            split_weight = need_weight and tokens > token_tile
            if split_weight:
                panel_grad = hidden.new_zeros((end - begin, width), dtype=acc_dtype)
            for start in range(0, tokens, token_tile):
                tile = slice(start, start + token_tile)
                if ctx.kernels is not None:
                    # Only recomputed logits can be overwritten in place.
                    scores = saved_logits if saved_logits is not None else F.linear(hidden[tile], shard)
                    dlogits = torch.empty_like(scores) if saved_logits is not None else scores
                    ctx.kernels.differentiate(
                        scores, targets[tile], maximum[tile], denominator[tile], upstream[tile], begin,
                        out=dlogits,
                    )
                    del scores
                else:
                    scores = F.linear(hidden[tile], shard).float()
                    scores.sub_(maximum[tile, None]).exp_().div_(denominator[tile, None])
                    index = targets[tile] - begin
                    owned = (index >= 0) & (index < end - begin)
                    scores.scatter_add_(1, index.clamp(0, end - begin - 1)[:, None],
                                        -owned[:, None].to(scores.dtype))
                    dlogits = scores.mul_(upstream[tile, None]).to(hidden.dtype)
                    del scores
                if need_weight:
                    if split_weight:
                        panel_grad.addmm_(dlogits.t().to(acc_dtype), hidden[tile].to(acc_dtype))
                    else:
                        torch.mm(dlogits.t(), hidden[tile], out=grad_weight[begin:end])
                if need_hidden:
                    if 2 * row_tile >= ctx.rows:
                        if begin == 0:
                            torch.mm(dlogits, shard, out=grad_hidden[tile])
                        else:
                            grad_hidden[tile].addmm_(dlogits, shard)
                    else:
                        grad_hidden[tile].add_(torch.mm(dlogits, shard))
                del dlogits
            if split_weight:
                grad_weight[begin:end].copy_(panel_grad)
                del panel_grad
        if need_hidden:
            grad_hidden = grad_hidden.to(hidden.dtype)
        return (grad_hidden, grad_weight) + (None,) * (len(ctx.needs_input_grad) - 2)


def local_vocab_cross_entropy(
    hidden, weight, labels, *, tp_group, remat_group, vocab_start, valid_rows,
    sequence_parallel, reduce_hidden_grad=True, token_capacity=None, vocab_group=None, cache_logits=False,
):
    """Return FP32 loss [batch, sequence] for the local GTP rank's tokens."""
    from .shard_embedding import resolve_token_capacity
    from megatron.core.tensor_parallel.mappings import (
        copy_to_tensor_model_parallel_region, gather_from_sequence_parallel_region,
        scatter_to_sequence_parallel_region,
    )

    if labels.ndim != 2 or labels.dtype not in (torch.int64, torch.int32):
        raise ValueError("Expected integer labels with shape [batch, sequence]")
    if not 0 <= valid_rows <= weight.shape[0]:
        raise ValueError("Invalid number of physical vocabulary rows")
    if torch.is_autocast_enabled(hidden.device.type) and hidden.dtype != torch.float64:
        dtype = torch.get_autocast_dtype(hidden.device.type)
        hidden, weight = hidden.to(dtype), weight.to(dtype)
    if tp_group.size() > 1:
        if sequence_parallel:
            hidden = gather_from_sequence_parallel_region(hidden, group=tp_group)
        elif reduce_hidden_grad:
            hidden = copy_to_tensor_model_parallel_region(hidden, group=tp_group)
    if hidden.shape[:2] != (labels.shape[1], labels.shape[0]):
        raise ValueError("Expected sequence-major decoder states matching the labels")
    count = labels.numel()
    hidden = hidden.reshape(count, weight.shape[1])
    targets = labels.transpose(0, 1).reshape(-1).long()
    capacity = resolve_token_capacity(hidden, count, token_capacity, remat_group)
    if count < capacity:
        hidden = F.pad(hidden, (0, 0, 0, capacity - count))
        targets = F.pad(targets, (0, capacity - count), value=-1)
    if remat_group.size() > 1:
        hidden = gather_from_sequence_parallel_region(hidden, group=remat_group)
        targets = gather_from_sequence_parallel_region(targets.contiguous(), group=remat_group)
    groups = (vocab_group,) if vocab_group is not None else (tp_group, remat_group)
    loss = _ProjectedCrossEntropy.apply(
        hidden, weight, targets, vocab_start, valid_rows, groups, cache_logits and torch.is_grad_enabled(),
    )
    if remat_group.size() > 1:
        # Backward gathers token gradients from all GTP ranks.
        loss = scatter_to_sequence_parallel_region(loss, group=remat_group)
    return loss[:count].view(labels.shape[1], labels.shape[0]).transpose(0, 1).contiguous()
