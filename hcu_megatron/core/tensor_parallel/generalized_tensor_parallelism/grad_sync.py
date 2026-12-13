# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from functools import wraps

import torch

from hcu_megatron.training import get_args


def start_grad_sync_wrapper(original):
    """Skip the all-reduce for synchronous, single-rank DP groups."""
    @wraps(original)
    def start_grad_sync(group, force_all_reduce=False):
        args = get_args()
        config = group.ddp_config
        if (args.gtp_weight_remat_size <= 1
                or (not args.gtp_shard_vocab and args.untie_embeddings_and_output_weights)
                or config.use_distributed_optimizer
                or config.overlap_grad_reduce or config.num_distributed_optimizer_instances != 1
                or args.enable_dynamic_grad_comp or force_all_reduce
                or group.grad_reduce_handle is not None
                or group.previous_grad_reduce_bucket_group is not None
                or torch.distributed.get_world_size(group=group.data_parallel_group) != 1):
            return original(group, force_all_reduce=force_all_reduce)

        # finish_grad_sync still copies staged gradients back to main_grad.
        stream = torch.cuda.current_stream()
        waited = set()
        for bucket in group.buckets:
            for param in bucket.params_list:
                event = getattr(param, '_cudagraph_wgrad_ready_event', None)
                if event is not None and id(event) not in waited:
                    stream.wait_event(event)
                    waited.add(id(event))
        for bucket in group.buckets:
            for param in bucket.params_with_extra_main_grads:
                dest = getattr(param, 'main_grad_copy_in_grad_buffer', None)
                if dest is not None:
                    dest.copy_(param.main_grad)
        if config.check_for_nan_in_grad or config.check_for_large_grads:
            group.check_grads(check_for_nan_or_inf=config.check_for_nan_in_grad,
                              check_for_large=config.check_for_large_grads)
        with torch.no_grad():
            for bucket in group.buckets:
                if bucket.gradient_scaling_factor != 1.0:
                    bucket.grad_data *= bucket.gradient_scaling_factor
    return start_grad_sync
