# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from functools import partial

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _mean_remat_gradient(grad, *, divisor):
    return None if grad is None else grad / divisor


def _finish_vocab_gradient(weight):
    ready = getattr(weight, "_grad_accum_hook", None)
    if ready is not None and weight.grad is not None:
        with torch.no_grad():
            weight.main_grad.add_(weight.grad)
            weight.grad = None
            weight.grad_added_to_main_grad = True
            ready()


def configure_vocab_gradient(weight, calculate_per_token_loss):
    """Average over GTP peers unless the loss is normalized by the global token count."""
    if not weight.requires_grad:
        return
    divisor = 1 if calculate_per_token_loss else weight.group.size()
    config = getattr(weight, "_local_vocab_grad_config", None)
    if config is not None and config[0] == id(weight):
        if config[1] != divisor:
            raise ValueError("cannot change remat gradient scaling on a configured vocabulary weight")
        return
    # Tied embedding and projection gradients must trigger a single DDP callback.
    if divisor > 1:
        weight.register_hook(partial(_mean_remat_gradient, divisor=divisor))
    weight.register_post_accumulate_grad_hook(_finish_vocab_gradient)
    weight._local_vocab_grad_config = (id(weight), divisor)


def local_vocab_range(weight, tp_start, tp_rows):
    """Map the physical GTP shard into global token IDs, excluding native GTP padding."""
    shard_rows = weight.size(0)
    offset = weight.group.rank() * shard_rows
    return tp_start + offset, max(0, min(shard_rows, tp_rows - offset))


def resolve_token_capacity(reference, count, capacity, group):
    """Use a fixed capacity or negotiate a common size for ragged batches."""
    if capacity is not None:
        if capacity < 1 or count > capacity:
            raise ValueError(f"token count {count} exceeds the configured token capacity {capacity}")
        return capacity
    if group.size() == 1:
        return max(1, count)
    largest = reference.new_tensor([count], dtype=torch.int64)
    dist.all_reduce(largest, op=dist.ReduceOp.MAX, group=group)
    return max(1, int(largest.item()))


def lookup_shard(embedding, input_ids, *, capacity=None):
    """Look up [batch, sequence] IDs, returning the native embedding output layout."""
    from megatron.core.tensor_parallel.mappings import (
        reduce_from_tensor_model_parallel_region,
        reduce_scatter_to_sequence_parallel_region,
    )

    local_weight = embedding.weight.view_as(embedding.weight)
    group = embedding.weight.group
    ids = input_ids.reshape(-1)
    count = ids.numel()
    capacity = resolve_token_capacity(ids, count, capacity, group)
    if count < capacity:
        ids = F.pad(ids, (0, capacity - count), value=-1)
    if group.size() > 1:
        gathered = ids.new_empty(group.size() * capacity)
        dist.all_gather_into_tensor(gathered, ids.contiguous(), group=group)
        ids = gathered

    first, valid_rows = local_vocab_range(
        embedding.weight, embedding.vocab_start_index, embedding.num_embeddings_per_partition
    )
    outside = (ids < first) | (ids >= first + valid_rows)
    indices = (ids - first).masked_fill_(outside, 0)
    if embedding.deterministic_mode:
        partial = local_weight[indices]
    else:
        partial = F.embedding(indices, local_weight)
    partial.masked_fill_(outside.unsqueeze(-1), 0)

    # Return each peer's tokens. Backward gathers gradients for all peers' tokens.
    result = reduce_scatter_to_sequence_parallel_region(partial, group=group)
    result = result[:count].reshape(*input_ids.shape, local_weight.size(1))
    if embedding.reduce_scatter_embeddings:
        return reduce_scatter_to_sequence_parallel_region(
            result.transpose(0, 1).contiguous(), group=embedding.tp_group
        )
    return reduce_from_tensor_model_parallel_region(result, group=embedding.tp_group)
