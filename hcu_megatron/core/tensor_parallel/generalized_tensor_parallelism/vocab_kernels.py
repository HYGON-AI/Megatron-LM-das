# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def _statistics(scores, ids, maxima, totals, predictions, columns: tl.constexpr,
                block: tl.constexpr):
    token = tl.program_id(0)
    column = tl.arange(0, block)
    present = column < columns
    x = tl.load(scores + token.to(tl.int64) * columns + column, mask=present,
                other=-float("inf")).to(tl.float32)
    maximum = tl.max(x, 0)
    # A whole local shard can be masked to -inf while a remote owner is finite.
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    total = tl.sum(tl.exp(x - shift), 0)
    label = tl.load(ids + token)
    prediction = tl.sum(tl.where(present & (column == label), x, 0.0), 0)
    tl.store(maxima + token, maximum)
    tl.store(totals + token, total)
    tl.store(predictions + token, prediction)


@triton.jit
def _rescale_statistics(local_max, global_max, ids, stats, tokens, rows, block: tl.constexpr):
    token = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = token < tokens
    local = tl.load(local_max + token, mask=valid, other=0.0)
    maximum = tl.load(global_max + token, mask=valid, other=0.0)
    label = tl.load(ids + token, mask=valid, other=-1)
    total = tl.load(stats + token, mask=valid, other=0.0)
    prediction = tl.load(stats + tokens + token, mask=valid, other=0.0)
    tl.store(stats + token, total * tl.exp(local - maximum), mask=valid)
    tl.store(stats + tokens + token,
             tl.where((label >= 0) & (label < rows), prediction - maximum, 0.0), mask=valid)


@triton.jit
def _differentiate(scores, out, ids, maxima, totals, upstream, columns: tl.constexpr,
                   upstream_stride: tl.constexpr, first_column, block: tl.constexpr):
    token = tl.program_id(0)
    column = tl.arange(0, block)
    present = column < columns
    offset = token.to(tl.int64) * columns + column
    x = tl.load(scores + offset, mask=present, other=-float("inf")).to(tl.float32)
    probability = tl.exp(x - tl.load(maxima + token)) / tl.load(totals + token)
    label = tl.load(ids + token)
    grad = (probability - (label == column + first_column).to(tl.float32))
    grad *= tl.load(upstream + token * upstream_stride)
    tl.store(out + offset, grad, mask=present)


def statistics(scores, ids, maxima, totals, predictions):
    n, columns = scores.shape
    _statistics[(n,)](
        scores, ids, maxima, totals, predictions, columns, triton.next_power_of_2(columns),
    )


def rescale_statistics(local_max, global_max, ids, stats, rows):
    """Move local sums and the owning rank's target to the global maximum's frame."""
    tokens = ids.numel()
    if tokens:
        block = 256
        _rescale_statistics[(triton.cdiv(tokens, block),)](
            local_max, global_max, ids, stats, tokens, rows, block,
        )


def differentiate(scores, ids, maxima, totals, upstream, first_column, *, out=None):
    n, columns = scores.shape
    _differentiate[(n,)](
        scores, scores if out is None else out, ids, maxima, totals, upstream, columns,
        upstream.stride(0), first_column,
        triton.next_power_of_2(columns),
    )
