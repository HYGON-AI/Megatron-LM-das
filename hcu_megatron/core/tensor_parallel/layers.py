# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
import os
import socket
import warnings
from functools import wraps
from typing import Callable, List, Optional

try:
    import byte_flux as flux
except ImportError:
    warnings.warn("flux is NOT installed")

import torch
from torch.nn.parameter import Parameter

from megatron.core.inference.utils import InferenceMode
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.parallel_state import (
    get_global_memory_buffer,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_world_size,
    get_pipeline_model_parallel_rank,
    get_pipeline_model_parallel_world_size,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    prepare_input_tensors_for_wgrad_compute,
    get_tensor_model_parallel_group_if_none,
)
from megatron.core.tensor_parallel.mappings import (
    _reduce,
    copy_to_tensor_model_parallel_region,
    reduce_from_tensor_model_parallel_region,
    gather_from_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    scatter_to_tensor_model_parallel_region,
)
from megatron.core.tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from megatron.core.tensor_parallel.layers import (
    custom_fwd,
    custom_bwd,
    dist_all_gather_func,
    dist_reduce_scatter_func,
    _initialize_affine_weight_cpu,
    _initialize_affine_weight_gpu,
    set_tensor_model_parallel_attributes,
)
from megatron.core.tensor_parallel.random import (
    get_cuda_rng_tracker,
    get_expert_parallel_rng_tracker_name,
)
from megatron.core.tensor_parallel import VocabParallelEmbedding as MegatronCoreVocabParallelEmbedding
from megatron.core.tensor_parallel.utils import VocabUtility

try:
    import fused_weight_gradient_mlp_cuda
except ImportError as e:
    raise warnings.warn(f"Failed to import fused_weight_gradient_mlp_cuda. {e}")

try:
    import transformer_engine  # pylint: disable=unused-import
    from transformer_engine.pytorch.module.base import get_dummy_wgrad

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

from hcu_megatron.training.arguments import get_adaptor_args


class VocabParallelEmbedding:
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        init_method: Callable,
        reduce_scatter_embeddings: bool = False,
        config: ModelParallelConfig,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
    ):
        super(MegatronCoreVocabParallelEmbedding, self).__init__()
        # Keep the input dimensions.
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.reduce_scatter_embeddings = reduce_scatter_embeddings
        self.tp_group = tp_group

        self.tp_group = get_tensor_model_parallel_group_if_none(self.tp_group)

        (self.vocab_start_index, self.vocab_end_index) = (
            VocabUtility.vocab_range_from_global_vocab_size(
                self.num_embeddings, get_pg_rank(self.tp_group), get_pg_size(self.tp_group)
            )
        )
        self.num_embeddings_per_partition = self.vocab_end_index - self.vocab_start_index
        self.deterministic_mode = config.deterministic_mode
        self.config = config

        self.use_inference_optimized_reduce_scatter = (
            getattr(config, 'transformer_impl', None) == 'inference_optimized'
        )

        # Allocate weights and initialize.
        from hcu_megatron.core.models.gpt.utils import get_skip_embedding_allocation
        if get_skip_embedding_allocation(): # getattr(args, "mtp_process", False) and args.schedule_method == "dualpipev":
            self.weight = None
        else:
            if config.use_cpu_initialization:
                self.weight = Parameter(
                    torch.empty(
                        self.num_embeddings_per_partition, self.embedding_dim, dtype=config.params_dtype
                    )
                )
                if config.perform_initialization:
                    _initialize_affine_weight_cpu(
                        self.weight,
                        self.num_embeddings,
                        self.embedding_dim,
                        self.num_embeddings_per_partition,
                        0,
                        init_method,
                        params_dtype=config.params_dtype,
                        rank=get_pg_rank(self.tp_group),
                        world_size=get_pg_size(self.tp_group),
                    )
                else:
                    set_tensor_model_parallel_attributes(
                        tensor=self.weight, is_parallel=True, dim=0, stride=1
                    )
            else:
                self.weight = Parameter(
                    torch.empty(
                        self.num_embeddings_per_partition,
                        self.embedding_dim,
                        device=torch.cuda.current_device(),
                        dtype=config.params_dtype,
                    )
                )
                if config.perform_initialization:
                    _initialize_affine_weight_gpu(self.weight, init_method, partition_dim=0, stride=1)
                else:
                    set_tensor_model_parallel_attributes(
                        tensor=self.weight, is_parallel=True, dim=0, stride=1
                    )

        self.gtp_remat_size = 1
        gtp_remat_group = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["gtp_remat"]
        ).gtp_remat
        if gtp_remat_group is not None and gtp_remat_group.size() > 1:
            from megatron.core.tensor_parallel.gtp_api import wrap_module_params_gtp

            wrap_module_params_gtp(self, ["weight"], gtp_remat_group)
            self.gtp_remat_size = gtp_remat_group.size()
            # Nothing prefetches embedding — it is head of the UNGRAPHED
            # chain in fwd, and its bwd bypasses all_gather_and_prefetch_bwd
            # via GTPEmbeddingWeight.backward.
            self.weight._need_weight_prefetch = False


def _gtp_training_forward(module):
    return module.training and torch.is_grad_enabled() and not InferenceMode.is_active()


def gtp_vocab_embedding_forward_wrapper(original):
    from .generalized_tensor_parallelism import shard_embedding

    @wraps(original)
    def forward(embedding, input_):
        if not getattr(embedding, '_gtp_local_vocab', False):
            return original(embedding, input_)
        shard_embedding.configure_vocab_gradient(embedding.weight, embedding.config.calculate_per_token_loss)
        capacity = embedding._gtp_vocab_token_bound if _gtp_training_forward(embedding) else None
        return shard_embedding.lookup_shard(embedding, input_, capacity=capacity)
    return forward


def materialize_gtp_vocab_weight(weight, rows):
    if not getattr(weight, 'is_gtp_weight_remat', False):
        return weight
    full = gather_from_sequence_parallel_region(weight.view_as(weight), group=weight.group)
    return full[:rows]


def gtp_column_parallel_linear_forward_wrapper(original):
    from .generalized_tensor_parallelism import shard_embedding, vocab_loss

    @wraps(original)
    def forward(layer, input_, weight=None, runtime_gather_output=None, *, vocab_labels=None):
        if not getattr(layer, '_gtp_local_vocab', False):
            return original(layer, input_, weight=weight, runtime_gather_output=runtime_gather_output)
        if weight is None:
            weight = layer.weight
        rows = layer.output_size_per_partition
        if getattr(weight, 'is_gtp_weight_remat', False):
            shard_embedding.configure_vocab_gradient(weight, layer.config.calculate_per_token_loss)
        if vocab_labels is None:
            return original(
                layer, input_, weight=materialize_gtp_vocab_weight(weight, rows),
                runtime_gather_output=runtime_gather_output,
            )
        first, count = shard_embedding.local_vocab_range(weight, layer.tp_group.rank() * rows, rows)
        training = _gtp_training_forward(layer)
        loss = vocab_loss.local_vocab_cross_entropy(
            input_, weight.view_as(weight), vocab_labels, tp_group=layer.tp_group,
            remat_group=weight.group, vocab_start=first, valid_rows=count,
            sequence_parallel=layer.sequence_parallel, reduce_hidden_grad=not layer.disable_grad_reduce,
            token_capacity=layer._gtp_vocab_token_bound if training else None, vocab_group=layer._gtp_vocab_group,
            cache_logits=training and getattr(layer, '_gtp_cache_logits', False),
        )
        return loss, None
    return forward


def get_tensor_model_parallel_node_size(group=None):
    """Get the number of nodes in the tensor model parallel group."""
    group = get_tensor_model_parallel_group_if_none(group)

    hostname = socket.gethostname()
    hostnames = [None] * get_pg_size(group)
    torch.distributed.all_gather_object(hostnames, hostname, group=group)
    num_nodes = len(set(hostnames))
    return num_nodes


def prepare_input_tensor_for_wgrad_compute(input_tensor):
    """Ensure grad_output is stored in a contiguous buffer."""
    # Doing gather + slicing during the NeMo forward pass can make this tensor
    # not be contiguous. PyTorch only checks if the tensor is contiguous, and only
    # clones it if it's not contiguous:
    # https://github.com/pytorch/pytorch/blob/c47cf9bc7f9e02f649ab4ed53fe4d35732c92ab6/torch/_refs/__init__.py#L2761
    input_tensor = input_tensor.contiguous()
    # Convert the tensor shapes to 2D for execution compatibility
    if input_tensor.dim() == 3:
        input_tensor = input_tensor.view(
            input_tensor.shape[0] * input_tensor.shape[1], input_tensor.shape[2]
        )

    return input_tensor


class AGLinear(torch.autograd.Function):
    @staticmethod
    @custom_fwd
    def forward(
        ctx,
        input,
        weight,
        bias,
        gradient_accumulation_fusion,
        allreduce_dgrad,
        sequence_parallel,
        grad_output_buffer,
        wgrad_deferral_limit,
        tp_group,
        transpose_weight=False,
        fw_ag_gemm_op=None,
        bw_gemm_rs_op=None,
        enable_bw_flux_gemmrs_op=True,
        save_flux_gather_input=False
    ):
        """Forward."""
        ctx.use_bias = bias is not None
        ctx.gradient_accumulation_fusion = gradient_accumulation_fusion
        ctx.allreduce_dgrad = allreduce_dgrad
        ctx.sequence_parallel = sequence_parallel
        ctx.wgrad_deferral_limit = wgrad_deferral_limit
        ctx.tp_group = tp_group
        ctx.grad_output_buffer = grad_output_buffer
        ctx.transpose_weight = transpose_weight
        ctx.enable_bw_flux_gemmrs_op = enable_bw_flux_gemmrs_op
        ctx.save_flux_gather_input = save_flux_gather_input
        if enable_bw_flux_gemmrs_op:
            ctx.bw_gemm_rs_op = bw_gemm_rs_op

        total_input = None
        if sequence_parallel:
            sequence_len, batch_size, input_hidden_size = input.size()
            output_hidden_size = weight.size(0)

            if fw_ag_gemm_op is None:
                fw_ag_gemm_op = flux.AGKernel(
                    tp_group,
                    get_tensor_model_parallel_node_size(),
                    sequence_len * batch_size * tp_group.size(),
                    output_hidden_size,
                    input_hidden_size,
                    input.dtype,
                    output_dtype=input.dtype,
                    transpose_weight=transpose_weight,
                    local_copy=False,
                    ring_mode=flux.AgRingMode.Auto,
                    allocate_output_on_init=False,
                )

            output = torch.empty((sequence_len * batch_size * tp_group.size(), weight.shape[0]),
                                 dtype=input.dtype,
                                 device=torch.cuda.current_device())
            output = fw_ag_gemm_op.forward(
                input.view(sequence_len * batch_size, -1),
                weight.t().contiguous() if transpose_weight else weight,
                bias=None,       # flux does not support the case where bias is not None
                input_scale=None,
                weight_scale=None,
                output_scale=None,
                fast_accum=False,
                output=output,
            )

            if ctx.save_flux_gather_input:
                total_input = fw_ag_gemm_op.gather_input().clone().view(-1, batch_size, input_hidden_size)

            output = output.view(sequence_len * tp_group.size(), batch_size, -1)
        else:
            output = torch.matmul(input, weight.t())

        if bias is not None:
            output = output + bias

        if sequence_parallel and ctx.save_flux_gather_input:
            ctx.save_for_backward(total_input, weight)
        else:
            ctx.save_for_backward(input, weight)

        return output

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output):
        """Backward."""
        input, weight = ctx.saved_tensors
        use_bias = ctx.use_bias
        grad_output_buffer = ctx.grad_output_buffer
        wgrad_deferral_limit = ctx.wgrad_deferral_limit
        tp_group = ctx.tp_group
        transpose_weight = not ctx.transpose_weight
        if ctx.enable_bw_flux_gemmrs_op:
            bw_gemm_rs_op = ctx.bw_gemm_rs_op

        wgrad_compute = weight.requires_grad
        if grad_output_buffer is not None:
            if wgrad_deferral_limit == 0 or len(grad_output_buffer) < wgrad_deferral_limit:
                grad_output_buffer.append(grad_output)
                wgrad_compute = False

        if wgrad_compute:
            if ctx.sequence_parallel:
                if ctx.save_flux_gather_input:
                    total_input = input
                else:
                    dim_size = list(input.size())
                    dim_size[0] = dim_size[0] * tp_group.size()

                    all_gather_buffer = get_global_memory_buffer().get_tensor(
                        dim_size, input.dtype, "mpu"
                    )
                    handle = dist_all_gather_func(
                        all_gather_buffer, input, group=tp_group, async_op=True
                    )

                    # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
                    # gather is scheduled before the input gradient computation
                    total_input = all_gather_buffer
            else:
                total_input = input

        if ctx.sequence_parallel and ctx.enable_bw_flux_gemmrs_op:
            sequence_len, batch_size, _ = grad_output.size()

            if bw_gemm_rs_op is None:
                input_hidden_size = weight.size(-1)
                bw_gemm_rs_op = flux.GemmRS(
                    tp_group,
                    get_tensor_model_parallel_node_size(),
                    sequence_len * batch_size,
                    input_hidden_size,
                    input.dtype,
                    input.dtype,
                    transpose_weight=transpose_weight,
                    fuse_reduction=False
                )

            grad_input = bw_gemm_rs_op.forward(
                grad_output.view(sequence_len * batch_size, -1),
                weight if transpose_weight else weight.t().contiguous(),
                bias=None,
                input_scale=None,
                weight_scale=None,
                output_scale=None,
                fast_accum=False
            )

            grad_input = grad_input.view(sequence_len // tp_group.size(), batch_size, -1)
        else:
            grad_input = grad_output.matmul(weight)

        if (
            wgrad_compute
            and ctx.sequence_parallel
            and not ctx.save_flux_gather_input
        ):
            handle.wait()

        if ctx.sequence_parallel and not ctx.enable_bw_flux_gemmrs_op:
            assert not ctx.allreduce_dgrad
            dim_size = list(input.size())
            if ctx.save_flux_gather_input:
                dim_size[0] = dim_size[0] // tp_group.size()
            sub_grad_input = torch.empty(
                dim_size, dtype=input.dtype, device=torch.cuda.current_device(), requires_grad=False
            )
            # reduce_scatter
            handle = dist_reduce_scatter_func(
                sub_grad_input, grad_input, group=tp_group, async_op=True
            )

        if wgrad_compute:
            grad_output, total_input = prepare_input_tensors_for_wgrad_compute(
                grad_output, total_input
            )

        if not ctx.sequence_parallel and ctx.allreduce_dgrad:
            if weight.requires_grad:
                # Asynchronous all-reduce
                handle = torch.distributed.all_reduce(
                    grad_input, group=tp_group, async_op=True
                )
            else:
                grad_input = _reduce(grad_input, tp_group)
                return grad_input, None, None, None, None, None, None, None, None, None, None, None, None, None

        if ctx.gradient_accumulation_fusion:
            if wgrad_compute:
                # In case of Megatron-FSDP, need to create main grad buffers in-place
                if hasattr(weight, "__fsdp_param__"):
                    weight.main_grad = weight.get_main_grad()
                    # Import here to avoid circular import
                    from megatron.core.extensions.transformer_engine import te_general_gemm

                    if te_general_gemm is not None:
                        # Use TE general_gemm to support mixed-precision output
                        # (e.g. bf16 input -> fp32 main_grad) which torch.matmul
                        # does not support via the out= parameter.
                        te_general_gemm(
                            total_input,
                            grad_output,
                            out_dtype=weight.main_grad.dtype,
                            layout="NT",
                            out=weight.main_grad,
                            grad=True,
                        )
                    else:
                        torch.matmul(grad_output.t(), total_input, out=weight.main_grad)
                else:
                    if weight.main_grad.dtype == torch.float32:
                        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(
                            total_input, grad_output, weight.main_grad
                        )
                    elif weight.main_grad.dtype in (torch.float16, torch.bfloat16):
                        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(
                            total_input, grad_output, weight.main_grad
                        )
                    else:
                        raise RuntimeError(
                            "Unsupported gradient type for gradient accumulation fusion"
                        )

            if hasattr(weight, 'grad_added_to_main_grad'):
                # When overlap_grad_reduce is True, need to ensure that backward hooks
                # are all run on the main backprop thread to prevent deadlocks. Setup
                # dummy grad_weight tensor to prevent backward hooks from being run
                # in a background thread.
                if getattr(weight, 'zero_out_wgrad', False):
                    if HAVE_TE:
                        # get_dummy_wgrad function in TE enables reuse of single dummy wgrad buffer
                        # across different layers/microbatches. The function accepts shape as list.
                        grad_weight = get_dummy_wgrad(
                            list(weight.main_grad.shape), input.dtype, zero=True
                        )
                    else:
                        grad_weight = torch.zeros(
                            weight.main_grad.shape,
                            dtype=input.dtype,
                            device=torch.cuda.current_device(),
                            requires_grad=False,
                        )
                else:
                    if HAVE_TE:
                        grad_weight = get_dummy_wgrad(list(weight.main_grad.shape), input.dtype)
                    else:
                        grad_weight = torch.empty(
                            weight.main_grad.shape,
                            dtype=input.dtype,
                            device=torch.cuda.current_device(),
                            requires_grad=False,
                        )
                weight.grad_added_to_main_grad = True
            else:
                grad_weight = None
        else:
            grad_weight = grad_output.t().matmul(total_input)
        grad_bias = grad_output.sum(dim=0) if use_bias else None

        bw_output = (
            None,              # gradient_accumulation_fusion
            None,              # allreduce_dgrad
            None,              # sequence_parallel
            None,              # grad_output_buffer
            None,              # wgrad_deferral_limit
            None,              # tp_group
            None,              # transpose_weight
            None,              # fw_ag_gemm_op
            None,              # bw_gemm_rs_op
            None,              # enable_bw_flux_gemmrs_op
            None,              # save_flux_gather_input
        )
        if ctx.sequence_parallel and not ctx.enable_bw_flux_gemmrs_op:
            handle.wait()
            return (sub_grad_input, grad_weight, grad_bias,) + bw_output

        if not ctx.sequence_parallel and ctx.allreduce_dgrad:
            handle.wait()

        return (grad_input, grad_weight, grad_bias,) + bw_output


def ag_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    gradient_accumulation_fusion: bool,
    allreduce_dgrad: bool,
    sequence_parallel: bool,
    grad_output_buffer: Optional[List[torch.Tensor]] = None,
    wgrad_deferral_limit: Optional[int] = 0,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    transpose_weight: Optional[bool] = False,
    fw_ag_gemm_op=None,
    bw_gemm_rs_op=None,
    enable_bw_flux_gemmrs_op=True,
    save_flux_gather_input=False,
) -> torch.Tensor:
    """Linear layer execution with asynchronous communication and
    gradient accumulation fusion in backprop.

    This has the option to accumulate the result of backprop
    calculation into an existing gradient buffer, preventing the need
    to do an additional addition kernel after the gradient
    calculation.

    Additionally, the tensor parallel all reduce of the input
    gradients can be done asynchronously with the calculation of
    the weight gradients.

    In the case of sequence parallelism, the reduce scatter of the
    input gradients is done asynchronously with the calcluation of the
    weight gradients.

    Use of this module requires that the environment variable
    CUDA_DEVICE_MAX_CONNECTIONS=1. There are a few collective
    operations, noted in the code, that should be scheduled before
    compute kernels to overlap the communication with the computation,
    which is necessary for a speedup but not for correctness so that
    ordering isn't imposed by the scheduler. Setting
    CUDA_DEVICE_MAX_CONNECTIONS=1 forces the kernels to be scheduled
    in the order they are called.

    Args:
        input (torch.Tensor required): input like torch.nn.functional.linear

        weight (torch.Tensor required): weight like torch.nn.functional.linear

        bias (torch.Tensor optional): bias like torch.nn.functional.linear

        gradient_accumulation_fusion (bool required): Perform the gradient
            accumulation fusion, requires the custom CUDA extension
            fused_weight_gradient_mlp_cuda module. To use
            gradient_accumulation_fusion you must install APEX with
            --cpp_ext and --cuda_ext. For example: "pip install
            --global-option=\"--cpp_ext\" --global-option=\"--cuda_ext .\"
            " Note that the extension requires CUDA>=11. Otherwise, you
            must turn off gradient accumulation fusion."

        allreduce_dgrad (bool required): Do the allreduce of input gradients.
            The allreduce is done asynchronously with the computation of weight
            gradients. If sequence_parallel is True, this must be
            False, as no all reduce is performed.

        sequence_parallel (bool required): Indicates that sequence
            parallelism is used and thus in the forward pass the input is
            all gathered, and the backward pass the input gradients are
            reduce scattered.

        grad_output_buffer (List[torch.Tensor] optional): Buffer used to save
            output gradients when embedding table wgrad compute is deferred.
            Defaults to None.

        wgrad_deferral_limit (int optional): Limit on the number of
            micro-batches for which embedding weight gradient GEMM should be
            deferred. Disable by setting this to 0. Defaults to 0.

        tp_group (torch.distributed.ProcessGroup required): The process group to use for tensor
                                                   parallel operations.

        transpose_weight: transpose weight.

        fw_ag_gemm_op: flux AGKernel for forward.

        bw_gemm_rs_op: flux GemmRS for backward.

    """

    tp_group = get_tensor_model_parallel_group_if_none(tp_group)

    args = [
        input,
        weight,
        bias,
        gradient_accumulation_fusion,
        allreduce_dgrad,
        sequence_parallel,
        grad_output_buffer,
        wgrad_deferral_limit,
        tp_group,
        transpose_weight,
        fw_ag_gemm_op,
        bw_gemm_rs_op,
        enable_bw_flux_gemmrs_op,
        save_flux_gather_input,
    ]

    if not ag_linear.warned:
        if os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') != "1":
            if sequence_parallel:
                warnings.warn(
                    "When using sequence parallelism it is recommended to set the "
                    "environment variable CUDA_DEVICE_MAX_CONNECTIONS to 1 for "
                    "maximum speedup"
                )
                ag_linear.warned = True

            if allreduce_dgrad:
                warnings.warn(
                    "When using async grad allreduce it is recommended to set the "
                    "environment variable CUDA_DEVICE_MAX_CONNECTIONS to 1 for "
                    "maximum speedup"
                )
                ag_linear.warned = True

    return AGLinear.apply(*args)


ag_linear.warned = False


class LinearRS(torch.autograd.Function):
    @staticmethod
    @custom_fwd
    def forward(
        ctx,
        input,
        weight,
        bias,
        gradient_accumulation_fusion,
        allreduce_dgrad,
        sequence_parallel,
        grad_output_buffer,
        wgrad_deferral_limit,
        tp_group,
        transpose_weight=False,
        fw_gemm_rs_op=None,
        bw_ag_gemm_op=None,
    ):
        """Forward."""
        ctx.save_for_backward(input, weight)
        ctx.use_bias = bias is not None
        ctx.gradient_accumulation_fusion = gradient_accumulation_fusion
        ctx.allreduce_dgrad = allreduce_dgrad
        ctx.sequence_parallel = sequence_parallel
        ctx.wgrad_deferral_limit = wgrad_deferral_limit
        ctx.tp_group = tp_group
        ctx.grad_output_buffer = grad_output_buffer
        ctx.transpose_weight = transpose_weight
        ctx.bw_ag_gemm_op = bw_ag_gemm_op

        sequence_len, batch_size, _ = input.size()
        output_hidden_size = weight.size(0)

        if sequence_parallel:
            if fw_gemm_rs_op is None:
                fw_gemm_rs_op = flux.GemmRS(
                    tp_group,
                    get_tensor_model_parallel_node_size(),
                    sequence_len * batch_size,
                    output_hidden_size,
                    input.dtype,
                    input.dtype,
                    transpose_weight=transpose_weight,
                    fuse_reduction=False,
                )

            output = fw_gemm_rs_op.forward(
                input.view(sequence_len * batch_size, -1),
                weight.t().contiguous() if transpose_weight else weight,
                bias=None,  # flux does not support the case where bias is not None
                input_scale=None,
                weight_scale=None,
                output_scale=None,
                fast_accum=False,
            )
            output = output.view(sequence_len // tp_group.size(), batch_size, -1)
        else:
            output = torch.matmul(input, weight.t())

        if bias is not None:
            output = output + bias

        return output

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output):
        """Backward."""
        input, weight = ctx.saved_tensors
        use_bias = ctx.use_bias
        grad_output_buffer = ctx.grad_output_buffer
        wgrad_deferral_limit = ctx.wgrad_deferral_limit
        tp_group = ctx.tp_group
        transpose_weight = not ctx.transpose_weight
        bw_ag_gemm_op = ctx.bw_ag_gemm_op

        wgrad_compute = weight.requires_grad
        if grad_output_buffer is not None:
            if wgrad_deferral_limit == 0 or len(grad_output_buffer) < wgrad_deferral_limit:
                grad_output_buffer.append(grad_output)
                wgrad_compute = False

        if ctx.sequence_parallel:
            sequence_len, batch_size, output_hidden_size = grad_output.size()
            input_hidden_size = weight.size(-1)

            if bw_ag_gemm_op is None:
                bw_ag_gemm_op = flux.AGKernel(
                    tp_group,
                    get_tensor_model_parallel_node_size(),
                    sequence_len * batch_size * tp_group.size(),
                    input_hidden_size,
                    output_hidden_size,
                    grad_output.dtype,
                    output_dtype=input.dtype,
                    transpose_weight=transpose_weight,
                    local_copy=False,
                    ring_mode=flux.AgRingMode.Auto,
                )

            grad_input = bw_ag_gemm_op.forward(
                grad_output.view(sequence_len * batch_size, -1),
                weight if transpose_weight else weight.t().contiguous(),
                bias=None,
                input_scale=None,
                weight_scale=None,
                output_scale=None,
                fast_accum=False,
            )
            grad_input = grad_input.view(sequence_len * tp_group.size(), batch_size, -1)
        else:
            grad_input = grad_output.matmul(weight)

        if not weight.requires_grad:
            grad_input, None, None, None, None, None, None, None, None, None, None

        if wgrad_compute:
            if ctx.sequence_parallel:
                total_grad_output = bw_ag_gemm_op.gather_input()
            else:
                total_grad_output = grad_output

            total_grad_output = prepare_input_tensor_for_wgrad_compute(total_grad_output)
            total_input = prepare_input_tensor_for_wgrad_compute(input)

        if ctx.gradient_accumulation_fusion:
            if wgrad_compute:
                # In case of Megatron-FSDP, need to create main grad buffers in-place
                if hasattr(weight, "__fsdp_param__"):
                    weight.main_grad = weight.get_main_grad()
                    torch.matmul(total_grad_output.t(), total_input, out=weight.main_grad)
                else:
                    if weight.main_grad.dtype == torch.float32:
                        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(
                            total_input, total_grad_output, weight.main_grad
                        )
                    elif weight.main_grad.dtype in (torch.float16, torch.bfloat16):
                        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(
                            total_input, total_grad_output, weight.main_grad
                        )
                    else:
                        raise RuntimeError(
                            "Unsupported gradient type for gradient accumulation fusion"
                        )

            if hasattr(weight, 'grad_added_to_main_grad'):
                # When overlap_grad_reduce is True, need to ensure that backward hooks
                # are all run on the main backprop thread to prevent deadlocks. Setup
                # dummy grad_weight tensor to prevent backward hooks from being run
                # in a background thread.
                if getattr(weight, 'zero_out_wgrad', False):
                    if HAVE_TE:
                        # get_dummy_wgrad function in TE enables reuse of single dummy wgrad buffer
                        # across different layers/microbatches. The function accepts shape as list.
                        grad_weight = get_dummy_wgrad(
                            list(weight.main_grad.shape), input.dtype, zero=True
                        )
                    else:
                        grad_weight = torch.zeros(
                            weight.main_grad.shape,
                            dtype=input.dtype,
                            device=torch.cuda.current_device(),
                            requires_grad=False,
                        )
                else:
                    if HAVE_TE:
                        grad_weight = get_dummy_wgrad(list(weight.main_grad.shape), input.dtype)
                    else:
                        grad_weight = torch.empty(
                            weight.main_grad.shape,
                            dtype=input.dtype,
                            device=torch.cuda.current_device(),
                            requires_grad=False,
                        )
                weight.grad_added_to_main_grad = True
            else:
                grad_weight = None
        else:
            grad_weight = total_grad_output.t().matmul(total_input)
        grad_bias = total_grad_output.sum(dim=0) if use_bias else None

        return grad_input, grad_weight, grad_bias, None, None, None, None, None, None, None, None, None


def linear_rs(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    gradient_accumulation_fusion: bool,
    allreduce_dgrad: bool,
    sequence_parallel: bool,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    grad_output_buffer: Optional[List[torch.Tensor]] = None,
    wgrad_deferral_limit: Optional[int] = 0,
    transpose_weight: Optional[bool] = False,
    fw_gemm_rs_op=None,
    bw_ag_gemm_op=None,
) -> torch.Tensor:
    """Linear layer execution with asynchronous communication and
    gradient accumulation fusion in backprop.

    This has the option to accumulate the result of backprop
    calculation into an existing gradient buffer, preventing the need
    to do an additional addition kernel after the gradient
    calculation.

    Additionally, the tensor parallel all reduce of the input
    gradients can be done asynchronously with the calculation of
    the weight gradients.

    In the case of sequence parallelism, the reduce scatter of the
    input gradients is done asynchronously with the calcluation of the
    weight gradients.

    Use of this module requires that the environment variable
    CUDA_DEVICE_MAX_CONNECTIONS=1. There are a few collective
    operations, noted in the code, that should be scheduled before
    compute kernels to overlap the communication with the computation,
    which is necessary for a speedup but not for correctness so that
    ordering isn't imposed by the scheduler. Setting
    CUDA_DEVICE_MAX_CONNECTIONS=1 forces the kernels to be scheduled
    in the order they are called.

    Args:
        input (torch.Tensor required): input like torch.nn.functional.linear

        weight (torch.Tensor required): weight like torch.nn.functional.linear

        bias (torch.Tensor optional): bias like torch.nn.functional.linear

        gradient_accumulation_fusion (bool required): Perform the gradient
            accumulation fusion, requires the custom CUDA extension
            fused_weight_gradient_mlp_cuda module. To use
            gradient_accumulation_fusion you must install APEX with
            --cpp_ext and --cuda_ext. For example: "pip install
            --global-option=\"--cpp_ext\" --global-option=\"--cuda_ext .\"
            " Note that the extension requires CUDA>=11. Otherwise, you
            must turn off gradient accumulation fusion."

        allreduce_dgrad (bool required): Do the allreduce of input gradients.
            The allreduce is done asynchronously with the computation of weight
            gradients. If sequence_parallel is True, this must be
            False, as no all reduce is performed.

        sequence_parallel (bool required): Indicates that sequence
            parallelism is used and thus in the forward pass the input is
            all gathered, and the backward pass the input gradients are
            reduce scattered.

        tp_group (torch.distributed.ProcessGroup required): The process group to use for tensor
                                                   parallel operations.

        grad_output_buffer (List[torch.Tensor] optional): Buffer used to save
            output gradients when embedding table wgrad compute is deferred.
            Defaults to None.

        wgrad_deferral_limit (int optional): Limit on the number of
            micro-batches for which embedding weight gradient GEMM should be
            deferred. Disable by setting this to 0. Defaults to 0.

        transpose_weight: transpose weight.

        fw_gemm_rs_op: flux AGKernel for forward.

        bw_ag_gemm_op: flux GemmRS for backward.

    """
    tp_group = get_tensor_model_parallel_group_if_none(tp_group)
    args = [
        input,
        weight,
        bias,
        gradient_accumulation_fusion,
        allreduce_dgrad,
        sequence_parallel,
        grad_output_buffer,
        wgrad_deferral_limit,
        tp_group,
        transpose_weight,
        fw_gemm_rs_op,
        bw_ag_gemm_op,
    ]

    if not linear_rs.warned:
        if os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') != "1":
            if sequence_parallel:
                warnings.warn(
                    "When using sequence parallelism it is recommended to set the "
                    "environment variable CUDA_DEVICE_MAX_CONNECTIONS to 1 for "
                    "maximum speedup"
                )
                linear_rs.warned = True

            if allreduce_dgrad:
                warnings.warn(
                    "When using async grad allreduce it is recommended to set the "
                    "environment variable CUDA_DEVICE_MAX_CONNECTIONS to 1 for "
                    "maximum speedup"
                )
                linear_rs.warned = True

    return LinearRS.apply(*args)


linear_rs.warned = False

_FW_AG_GEMM_KERNELS = None
_FW_GEMM_RS_KERNELS = None
_BW_AG_GEMM_KERNELS = None
_BW_GEMM_RS_KERNELS = None

SHARE_AG_GEMM_OP = int(os.environ.get("SHARE_FLUX_AG_GEMM_OP", 1))
SHARE_GEMM_RS_OP = int(os.environ.get("SHARE_FLUX_GEMM_RS_OP", 1))

def get_fw_ag_gemm_kernel(flux_params: tuple):
    def _get_fw_ag_gemm_kernel():
        (
            sequence_len,
            batch_size,
            input_hidden_size,
            output_hidden_size,
            input_dtype,
            transpose_weight,
        ) = flux_params

        fw_ag_gemm_op = flux.AGKernel(
            get_tensor_model_parallel_group(),
            get_tensor_model_parallel_node_size(),
            sequence_len * batch_size * get_tensor_model_parallel_world_size(),
            output_hidden_size,
            input_hidden_size,
            input_dtype,
            output_dtype=input_dtype,
            transpose_weight=transpose_weight,
            local_copy=False,
            ring_mode=flux.AgRingMode.Auto,
            allocate_output_on_init=False,
        )
        return fw_ag_gemm_op

    if SHARE_AG_GEMM_OP:
        global _FW_AG_GEMM_KERNELS

        if _FW_AG_GEMM_KERNELS is None:
            _FW_AG_GEMM_KERNELS = {}

        if flux_params not in _FW_AG_GEMM_KERNELS:
            _FW_AG_GEMM_KERNELS[flux_params] = _get_fw_ag_gemm_kernel()

        return _FW_AG_GEMM_KERNELS[flux_params]

    return _get_fw_ag_gemm_kernel()


def get_fw_gemm_rs_kernel(flux_params: tuple):
    def _get_fw_gemm_rs_kernel():
        (
            sequence_len,
            batch_size,
            _,
            output_hidden_size,
            input_dtype,
            transpose_weight,
        ) = flux_params
        fw_gemm_rs_op = flux.GemmRS(
            get_tensor_model_parallel_group(),
            get_tensor_model_parallel_node_size(),
            sequence_len * batch_size,
            output_hidden_size,
            input_dtype,
            input_dtype,
            transpose_weight=transpose_weight,
            fuse_reduction=False
        )
        return fw_gemm_rs_op

    if SHARE_GEMM_RS_OP:
        global _FW_GEMM_RS_KERNELS

        if _FW_GEMM_RS_KERNELS is None:
            _FW_GEMM_RS_KERNELS = {}

        if flux_params not in _FW_GEMM_RS_KERNELS:
            _FW_GEMM_RS_KERNELS[flux_params] = _get_fw_gemm_rs_kernel()

        return _FW_GEMM_RS_KERNELS[flux_params]

    return _get_fw_gemm_rs_kernel()


def get_bw_ag_gemm_kernel(flux_params: tuple):
    def _get_bw_ag_gemm_kernel():
        (
            sequence_len,
            batch_size,
            input_hidden_size,
            output_hidden_size,
            input_dtype,
            transpose_weight,
        ) = flux_params

        bw_ag_gemm_op = flux.AGKernel(
            get_tensor_model_parallel_group(),
            get_tensor_model_parallel_node_size(),
            sequence_len * batch_size,
            input_hidden_size,
            output_hidden_size,
            input_dtype,
            output_dtype=input_dtype,
            transpose_weight=not transpose_weight,
            local_copy=False,
            ring_mode=flux.AgRingMode.Auto,
        )
        return bw_ag_gemm_op

    if SHARE_AG_GEMM_OP:
        global _BW_AG_GEMM_KERNELS

        if _BW_AG_GEMM_KERNELS is None:
            _BW_AG_GEMM_KERNELS = {}

        if flux_params not in _BW_AG_GEMM_KERNELS:
            _BW_AG_GEMM_KERNELS[flux_params] = _get_bw_ag_gemm_kernel()

        return _BW_AG_GEMM_KERNELS[flux_params]

    return _get_bw_ag_gemm_kernel()


def get_bw_gemm_rs_kernel(flux_params: tuple):
    def _get_bw_gemm_rs_kernel():
        (
            sequence_len,
            batch_size,
            input_hidden_size,
            _,
            input_dtype,
            transpose_weight,
        ) = flux_params

        bw_gemm_rs_op = flux.GemmRS(
            get_tensor_model_parallel_group(),
            get_tensor_model_parallel_node_size(),
            sequence_len * batch_size * get_tensor_model_parallel_world_size(),
            input_hidden_size,
            input_dtype,
            input_dtype,
            transpose_weight=not transpose_weight,
            fuse_reduction=False
        )
        return bw_gemm_rs_op

    if SHARE_GEMM_RS_OP:
        global _BW_GEMM_RS_KERNELS

        if _BW_GEMM_RS_KERNELS is None:
            _BW_GEMM_RS_KERNELS = {}

        if flux_params not in _BW_GEMM_RS_KERNELS:
            _BW_GEMM_RS_KERNELS[flux_params] = _get_bw_gemm_rs_kernel()

        return _BW_GEMM_RS_KERNELS[flux_params]

    return _get_bw_gemm_rs_kernel()


class FluxColumnParallelLinear(ColumnParallelLinear):
    """Linear layer with column parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its second dimension as A = [A_1, ..., A_p].

    Args:
        input_size:
            first dimension of matrix A.
        output_size:
            second dimension of matrix A.
        bias:
            If true, add bias
        gather_output:
            If true, call all-gather on output and make Y available to all GPUs,
            otherwise, every GPU will have its output which is Y_i = XA_i
        init_method:
            method to initialize weights. Note that bias is always set to zero.
        stride:
            For the strided linear layers.
        keep_master_weight_for_test:
            This was added for testing and should be set to False. It
            returns the master weights used for initialization.
        skip_bias_add:
            If True, do not add the bias term, instead return it to be added by the
            caller. This enables performance optimizations where bias can be fused with other
            elementwise operations.
        skip_weight_param_allocation:
            If True, weight parameter is not allocated and must be passed
            as a keyword argument `weight` during the forward pass. Note that this does not
            affect bias, which will be allocated if bias is True. Defaults to False.
        embedding_activation_buffer:
            This buffer holds the input activations of the final embedding
            linear layer on the last pipeline stage when defer_embedding_wgrad_compute is enabled.
        grad_output_buffer:
            This buffer holds the gradient outputs of the final embedding linear
            layer on the last pipeline stage when defer_embedding_wgrad_compute is enabled.
        is_expert:
            If True, the layer is treated as an MoE expert layer.
        config:
            ModelParallelConfig object
        tp_comm_buffer_name:
            Communication buffer name is not used in non-Transformer-Engine modules.
        disable_grad_reduce:
            If True, reduction of output gradients across tensor-parallel ranks
            will be disabled. Defaults to False. This feature is used by Lora Adapter in Nemo to
            delay and fuse reduction along with other gradients for performance optimization.
    """

    def __init__(
        self,
        input_size,
        output_size,
        *,
        config: ModelParallelConfig,
        init_method: Callable,
        bias=True,
        gather_output=False,
        stride=1,
        keep_master_weight_for_test=False,
        skip_bias_add=False,
        skip_weight_param_allocation: bool = False,
        embedding_activation_buffer: Optional[List[torch.Tensor]] = None,
        grad_output_buffer: Optional[List[torch.Tensor]] = None,
        is_expert: bool = False,
        tp_comm_buffer_name: Optional[str] = None,  # Not used
        disable_grad_reduce: bool = False,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
    ):
        super(FluxColumnParallelLinear, self).__init__(
            input_size=input_size,
            output_size=output_size,
            config=config,
            init_method=init_method,
            bias=bias,
            gather_output=gather_output,
            stride=stride,
            keep_master_weight_for_test=keep_master_weight_for_test,
            skip_bias_add=skip_bias_add,
            skip_weight_param_allocation=skip_weight_param_allocation,
            embedding_activation_buffer=embedding_activation_buffer,
            grad_output_buffer=grad_output_buffer,
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            disable_grad_reduce=disable_grad_reduce,
            tp_group=tp_group,
            name=name,
        )

        # flux params
        args = get_adaptor_args()
        self._forward_impl = ag_linear
        self.flux_transpose_weight = getattr(self.config, "flux_transpose_weight", False)
        self.previous_flux_params = (None,) * 6
        self.fw_ag_gemm_op = None
        self.bw_gemm_rs_op = None
        self.enable_bw_flux_gemmrs_op = getattr(args, "enable_bw_flux_gemmrs_op", True)
        self.save_flux_gather_input = getattr(args, "save_flux_gather_input", False)

    def forward(
        self,
        input_: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
    ):
        """Forward of ColumnParallelLinear

        Args:
            input_:
                3D tensor whose order of dimension is [sequence, batch, hidden]
            weight (optional):
                weight tensor to use, compulsory when skip_weight_param_allocation is True.
            runtime_gather_output (bool): Gather output at runtime. Default None means
                `gather_output` arg in the constructor will be used.

        Returns:
            - output
            - bias

        """
        if weight is None:
            if self.weight is None:
                raise RuntimeError(
                    "weight was not supplied to ColumnParallelLinear forward pass "
                    "and skip_weight_param_allocation is True."
                )
            weight = self.weight
        else:
            # Check the weight passed in is the correct shape
            expected_shape = (self.output_size_per_partition, self.input_size)
            if weight.shape != expected_shape:
                raise RuntimeError(
                    f"supplied weight's shape is {tuple(weight.shape)}, "
                    f"not {expected_shape} as expected"
                )

        bias = self.bias if not self.skip_bias_add else None

        if (
            self.allreduce_dgrad
            or self.sequence_parallel
            or self.explicit_expert_comm
            or self.disable_grad_reduce
        ):
            input_parallel = input_
        else:
            input_parallel = copy_to_tensor_model_parallel_region(input_, group=self.tp_group)

        if self.config.defer_embedding_wgrad_compute:
            if (
                self.config.wgrad_deferral_limit == 0
                or len(self.embedding_activation_buffer) < self.config.wgrad_deferral_limit
            ):
                self.embedding_activation_buffer.append(input_parallel)

        # flux kernels.
        if self.sequence_parallel:
            sequence_len, batch_size, input_hidden_size = input_parallel.size()
            output_hidden_size = weight.size(0)
            current_flux_params = (
                sequence_len,
                batch_size,
                input_hidden_size,
                output_hidden_size,
                input_parallel.dtype,
                self.flux_transpose_weight,
            )

            if (
                self.fw_ag_gemm_op is None
                or current_flux_params != self.previous_flux_params
            ):
                self.fw_ag_gemm_op = get_fw_ag_gemm_kernel(current_flux_params)
                self.bw_gemm_rs_op = get_bw_gemm_rs_kernel(current_flux_params)

            self.previous_flux_params = current_flux_params

        allreduce_dgrad = False if self.explicit_expert_comm else self.allreduce_dgrad

        if self.config._cpu_offloading_context is not None:
            if self.config._cpu_offloading_context.inside_context is True:
                if not HAVE_TE:
                    assert (
                        self.config.cpu_offloading is False
                    ), "CPU Offloading cannot be enabled while TE is not present"
                else:
                    input_parallel.activation_offloading = self.config.cpu_offloading_activations

        output_parallel = self._forward_impl(
            input=input_parallel,
            weight=weight,
            bias=bias,
            gradient_accumulation_fusion=self.gradient_accumulation_fusion,
            allreduce_dgrad=allreduce_dgrad,
            sequence_parallel=False if self.explicit_expert_comm else self.sequence_parallel,
            grad_output_buffer=self.grad_output_buffer if self.config.defer_embedding_wgrad_compute else None,
            wgrad_deferral_limit=self.config.wgrad_deferral_limit if self.config.defer_embedding_wgrad_compute else None,
            tp_group=self.tp_group,
            transpose_weight=self.flux_transpose_weight,
            fw_ag_gemm_op=self.fw_ag_gemm_op,
            bw_gemm_rs_op=self.bw_gemm_rs_op,
            enable_bw_flux_gemmrs_op=self.enable_bw_flux_gemmrs_op,
            save_flux_gather_input=self.save_flux_gather_input,
        )

        gather_output = self.gather_output
        # Use the runtime gather output if it's set explicitly.
        if runtime_gather_output is not None:
            gather_output = runtime_gather_output

        if gather_output:
            # All-gather across the partitions.
            if self.use_inference_optimized_all_gather and not self.training:
                # Deferred to avoid circular import: inference_layers → TE → layers.
                from megatron.core.tensor_parallel.inference_layers import inference_all_gather_from_tensor_model_parallel_region

                output = inference_all_gather_from_tensor_model_parallel_region(
                    output_parallel, self.tp_group, self.config
                )
            else:
                output = gather_from_tensor_model_parallel_region(
                    output_parallel, group=self.tp_group
                )
        else:
            output = output_parallel
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def __repr__(self):
        tp = self.output_size // self.output_size_per_partition
        use_bias = self.bias is not None
        return (
            f"{type(self).__name__}(in_features={self.input_size}, "
            f"out_features={self.output_size_per_partition}, bias={use_bias}, TP={tp})"
        )


class FluxRowParallelLinear(RowParallelLinear):
    """Linear layer with row parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along its first dimension and X
    along its second dimension. A = transpose([A_1 .. A_p]) X = [X_1, ..., X_p]

    Args:
        input_size:
            first dimension of matrix A.
        output_size:
            second dimension of matrix A.
        bias:
            If true, add bias. Note that bias is not parallelized.
        input_is_parallel:
            If true, we assume that the input is already split across the GPUs
            and we do not split again.
        init_method:
            method to initialize weights. Note that bias is always set to zero.
        stride:
            For the strided linear layers.
        keep_master_weight_for_test:
            This was added for testing and should be set to False. It returns the master weights
            used for initialization.
        skip_bias_add:
            If True, do not add the bias term, instead return it to be added by the
            caller. This enables performance optimizations where bias can be fused with other
            elementwise operations.
        is_expert:
            If True, the layer is treated as an MoE expert layer
        tp_comm_buffer_name:
            Communication buffer name. Not used in non-Transformer-Engine modules.
        config:
            ModelParallelConfig object

    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: ModelParallelConfig,
        init_method: Callable,
        bias: bool,
        input_is_parallel: bool,
        skip_bias_add: bool,
        stride: int = 1,
        keep_master_weight_for_test: bool = False,
        is_expert: bool = False,
        tp_comm_buffer_name: str | None = None,  # Not used
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
    ):

        super(FluxRowParallelLinear, self).__init__(
            input_size=input_size,
            output_size=output_size,
            config=config,
            init_method=init_method,
            bias=bias,
            input_is_parallel=input_is_parallel,
            skip_bias_add=skip_bias_add,
            stride=stride,
            keep_master_weight_for_test=keep_master_weight_for_test,
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            tp_group=tp_group,
            name=name,
        )

        # flux params
        self._forward_impl = linear_rs
        self.flux_transpose_weight = getattr(self.config, "flux_transpose_weight", False)
        self.previous_flux_params = (None,) * 6
        self.fw_gemm_rs_op = None
        self.bw_ag_gemm_op = None

    def forward(self, input_):
        """Forward of RowParallelLinear

        Args:
            input_: 3D tensor whose order of dimension is [sequence, batch, hidden]

        Returns:
            - output
            - bias
        """

        # Set up backprop all-reduce.
        if self.input_is_parallel:
            input_parallel = input_
        else:
            assert not self.sequence_parallel
            input_parallel = scatter_to_tensor_model_parallel_region(input_, group=self.tp_group)

        # flux kernels

        if self.sequence_parallel:
            sequence_len, batch_size, input_hidden_size = input_parallel.size()
            output_hidden_size = self.weight.size(0)

            current_flux_params = (
                sequence_len,
                batch_size,
                input_hidden_size,
                output_hidden_size,
                input_parallel.dtype,
                self.flux_transpose_weight,
            )

            if (
                self.fw_gemm_rs_op is None
                or current_flux_params != self.previous_flux_params
            ):
                self.fw_gemm_rs_op = get_fw_gemm_rs_kernel(current_flux_params)
                self.bw_ag_gemm_op = get_bw_ag_gemm_kernel(current_flux_params)

            self.previous_flux_params = current_flux_params

        if self.config._cpu_offloading_context is not None:
            if self.config._cpu_offloading_context.inside_context is True:
                if not HAVE_TE:
                    assert (
                        self.config.cpu_offloading is False
                    ), "CPU Offloading cannot be enabled while TE is not present"
                else:
                    input_parallel.activation_offloading = self.config.cpu_offloading_activations

        output_parallel = self._forward_impl(
            input=input_parallel,
            weight=self.weight,
            bias=None,
            gradient_accumulation_fusion=self.gradient_accumulation_fusion,
            allreduce_dgrad=False,
            sequence_parallel=False if self.explicit_expert_comm else self.sequence_parallel,
            tp_group=None,
            grad_output_buffer=None,
            transpose_weight=self.flux_transpose_weight,
            fw_gemm_rs_op=self.fw_gemm_rs_op,
            bw_ag_gemm_op=self.bw_ag_gemm_op
        )

        if self.explicit_expert_comm:
            assert self.skip_bias_add
            output_ = output_parallel
        elif self.sequence_parallel:
            output_ = output_parallel
        else:
            output_ = reduce_from_tensor_model_parallel_region(output_parallel, group=self.tp_group)

        if not self.skip_bias_add:
            output_bias = None
            output = (output_ + self.bias) if self.bias is not None else output_
        else:
            output = output_
            output_bias = self.bias
        return output, output_bias

    def __repr__(self):
        tp = self.input_size // self.input_size_per_partition
        use_bias = self.bias is not None
        return (
            f"{type(self).__name__}(in_features={self.input_size_per_partition}, "
            f"out_features={self.output_size}, bias={use_bias}, TP={tp})"
        )


def _initialize_affine_weight_gpu(
        weight,
        init_method,
        partition_dim,
        stride=1,
        is_expert=False,
        params_dtype=torch.float32,
    ):
    """Initialize affine weight for model parallel on GPU."""

    set_tensor_model_parallel_attributes(
        tensor=weight, is_parallel=True, dim=partition_dim, stride=stride
    )

    adaptor_args = get_adaptor_args()
    if adaptor_args.enable_vocab_parallel:
        # Initialize master weight
        per_partition_size, input_size = weight.size()
        master_weight = torch.empty(
            per_partition_size * get_pipeline_model_parallel_world_size(),
            input_size,
            device=torch.cuda.current_device(),
            dtype=params_dtype,
            requires_grad=False
        )

        if not is_expert:
            with get_cuda_rng_tracker().fork():
                init_method(master_weight)
        else:
            with get_cuda_rng_tracker().fork(get_expert_parallel_rng_tracker_name()):
                init_method(master_weight)

        # Split and copy
        weight_list = torch.split(master_weight, per_partition_size, dim=partition_dim)

        with torch.no_grad():
            # all tensors must live on the same device
            weight.data.copy_(weight_list[get_pipeline_model_parallel_rank()])

        return

    if not is_expert:
        with get_cuda_rng_tracker().fork():
            init_method(weight)
    else:
        with get_cuda_rng_tracker().fork(get_expert_parallel_rng_tracker_name()):
            init_method(weight)
