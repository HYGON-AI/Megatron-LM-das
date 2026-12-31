# SPDX-License-Identifier: BSD-3-Clause
# Projection tiling adapted from GCore, gpatch_v4/kernel/tilelang/linear_cross_entropy.py.
# Tencent is pleased to support the open source community by making Wechat-YATT available.
#
# Copyright (C) 2025 Tencent.  All rights reserved.
#
# Wechat-YATT is licensed under the BSD 3-Clause License.
#
#
# Terms of the BSD 3-Clause License:
# --------------------------------------------------------------------
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
#   following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
#   disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
#   following disclaimer in the documentation and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
#   products derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
#   INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
#   INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
#   SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
#   THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING
#   IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Memory-bounded linear cross entropy for packed BF16 training on BW1101.

This opt-in TileLang path uses a full vocabulary on each rank and returns a
sum so that the caller can normalize by the global number of labeled tokens.
"""

from typing import Callable

import tilelang
import tilelang.language as T
import torch
from torch import Tensor

_PASSES = {
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}
_LOG2_E = 1.4426950408889634
# BW1101 BF16 projection tiles and vocabulary partition.
_M, _N, _K = 128, 128, 64
_SPLIT = 2048


@tilelang.jit(out_idx=[-1], pass_configs=_PASSES)
def _partial_softmax(width: int, vocab: int):
    rows = T.dynamic("rows")
    splits = (vocab + _SPLIT - 1) // _SPLIT

    # TileLang parses tensor shapes as calls in kernel annotations.
    @T.prim_func
    def kernel(
        x: T.Tensor([rows, width], T.bfloat16),  # type: ignore[valid-type]
        w: T.Tensor([vocab, width], T.bfloat16),  # type: ignore[valid-type]
        stats: T.Tensor([2, splits, rows], T.float32),  # type: ignore[valid-type]
    ):
        with T.Kernel(T.ceildiv(rows, _M), splits, threads=256) as (i, part):
            xs = T.alloc_shared([_M, _K], T.bfloat16)
            ws = T.alloc_shared([_N, _K], T.bfloat16)
            logits = T.alloc_fragment([_M, _N], T.float32)
            exps = T.alloc_fragment([_M, _N], T.float32)
            maximum = T.alloc_fragment([_M], T.float32)
            previous = T.alloc_fragment([_M], T.float32)
            total = T.alloc_fragment([_M], T.float32)
            subtotal = T.alloc_fragment([_M], T.float32)
            T.fill(maximum, -T.infinity(T.float32))
            T.clear(total)
            for block in T.serial(_SPLIT // _N):
                start = part * _SPLIT + block * _N
                T.clear(logits)
                for k in T.Pipelined(width // _K, num_stages=2):
                    T.copy(x[i * _M : (i + 1) * _M, k * _K : (k + 1) * _K], xs)
                    T.copy(w[start : start + _N, k * _K : (k + 1) * _K], ws)
                    T.gemm(xs, ws, logits, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for a, b in T.Parallel(_M, _N):
                    logits[a, b] = T.if_then_else(start + b < vocab, logits[a, b], -T.infinity(T.float32))
                T.copy(maximum, previous)
                T.reduce_max(logits, maximum, dim=1, clear=True)
                for a in T.Parallel(_M):
                    maximum[a] = T.max(maximum[a], previous[a])
                for a, b in T.Parallel(_M, _N):
                    exps[a, b] = T.exp2((logits[a, b] - maximum[a]) * _LOG2_E)
                T.reduce_sum(exps, subtotal, dim=1)
                for a in T.Parallel(_M):
                    total[a] = total[a] * T.exp2((previous[a] - maximum[a]) * _LOG2_E) + subtotal[a]
            for a in T.Parallel(_M):
                if i * _M + a < rows:
                    stats[0, part, i * _M + a] = maximum[a]
                    stats[1, part, i * _M + a] = total[a]

    return kernel


@tilelang.jit(out_idx=[-1], pass_configs=_PASSES)
def _project_gradient(width: int):
    rows = T.dynamic("rows")
    vocab = T.dynamic("vocab")

    # TileLang parses tensor shapes as calls in kernel annotations.
    @T.prim_func
    def kernel(
        x: T.Tensor([rows, width], T.bfloat16),  # type: ignore[valid-type]
        w: T.Tensor([vocab, width], T.bfloat16),  # type: ignore[valid-type]
        labels: T.Tensor([rows], T.int64),  # type: ignore[valid-type]
        lse: T.Tensor([rows], T.float32),  # type: ignore[valid-type]
        scale: T.Tensor([1], T.float32),  # type: ignore[valid-type]
        offset: T.int64,
        out: T.Tensor([rows, vocab], T.bfloat16),  # type: ignore[valid-type]
    ):
        with T.Kernel(T.ceildiv(rows, _M), T.ceildiv(vocab, _N), threads=256) as (i, j):
            xs = T.alloc_shared([_M, _K], T.bfloat16)
            ws = T.alloc_shared([_N, _K], T.bfloat16)
            logits = T.alloc_fragment([_M, _N], T.float32)
            T.clear(logits)
            for k in T.Pipelined(width // _K, num_stages=2):
                T.copy(x[i * _M : (i + 1) * _M, k * _K : (k + 1) * _K], xs)
                T.copy(w[j * _N : (j + 1) * _N, k * _K : (k + 1) * _K], ws)
                T.gemm(xs, ws, logits, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
            for a, b in T.Parallel(_M, _N):
                row = i * _M + a
                col = j * _N + b
                if row < rows and col < vocab:
                    p = T.exp2((logits[a, b] - lse[row]) * _LOG2_E)
                    out[row, col] = scale[0] * (p - T.if_then_else(offset + col == labels[row], 1.0, 0.0))

    return kernel


class _LinearLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, labels: Tensor) -> Tensor:
        # TileLang out_idx=[-1] turns the last TIR buffer into the return value.
        softmax: Callable[[Tensor, Tensor], Tensor] = _partial_softmax(x.size(1), weight.size(0))
        # pylint: disable-next=no-value-for-parameter
        maxima, sums = softmax(x, weight).unbind(0)
        peak = maxima.amax(0)
        lse = peak + ((maxima - peak).exp() * sums).sum(0).log()
        target = (x.float() * weight.index_select(0, labels).float()).sum(-1)
        ctx.save_for_backward(x, weight, labels, lse)
        return (lse - target).sum()

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, None]:
        x, weight, labels, lse = ctx.saved_tensors
        dx = torch.zeros_like(x)
        dw = torch.empty_like(weight)
        project: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, int], Tensor] = _project_gradient(x.size(1))
        # Recompute logits in vocabulary slices, keeping the BF16 scratch buffer below 1 GiB.
        chunk = max(1, min(32768, (1 << 30) // (x.size(0) * x.element_size())))
        for start in range(0, weight.size(0), chunk):
            w = weight[start : start + chunk]
            # As in forward, TileLang supplies the final output buffer.
            # pylint: disable-next=no-value-for-parameter
            delta = project(x, w, labels, lse, grad.reshape(1).contiguous(), start)
            dx.addmm_(delta, w)
            torch.mm(delta.t(), x, out=dw[start : start + chunk])
            del delta
        return dx, dw, None


def packed_linear_cross_entropy(hidden: Tensor, weight: Tensor, labels: Tensor) -> Tensor:
    """Sum token losses without projecting ignored positions or retaining full logits.

    Args:
        hidden: BF16 activations with hidden dimension last, already normalized.
        weight: Unsharded BF16 vocabulary projection [vocabulary, hidden].
        labels: Shifted int64 targets in hidden row order. Use -100 for ignored tokens.
    """
    if hidden.dtype != torch.bfloat16 or weight.dtype != hidden.dtype or labels.dtype != torch.int64:
        raise TypeError("Expected BF16 hidden states and weight, and int64 targets")
    if hidden.ndim < 2 or weight.ndim != 2 or weight.numel() == 0:
        raise ValueError("Expected at least one hidden row dimension and a nonempty weight matrix")
    if weight.size(1) != hidden.size(-1) or weight.size(1) % _K:
        raise ValueError("Projection width must match the hidden dimension and be divisible by 64")
    if hidden.shape[:-1] != labels.shape or not weight.is_contiguous():
        raise ValueError("Expected one target per hidden state and contiguous vocabulary weights")
    if not hidden.is_cuda or hidden.device != labels.device or hidden.device != weight.device:
        raise ValueError("All inputs must be on the same accelerator")
    flat = labels.reshape(-1)
    keep = (flat != -100).nonzero(as_tuple=True)[0]
    x = hidden.reshape(-1, hidden.size(-1)).index_select(0, keep)
    if keep.numel() == 0:
        # Keep both gradient hooks alive on ranks without supervised positions.
        return x.float().sum() + weight[:0].float().sum()
    return _LinearLoss.apply(x, weight, flat.index_select(0, keep))
