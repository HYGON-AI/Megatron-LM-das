# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from functools import wraps

import torch

from megatron.core import parallel_state
from megatron.core.config_logger import has_config_logger_enabled
from megatron.core.inference.utils import InferenceMode
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, VocabParallelEmbedding
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

from hcu_megatron.training import get_args

from .grad_sync import start_grad_sync_wrapper
from .shard_embedding import configure_vocab_gradient, local_vocab_range, lookup_shard
from .vocab_loss import local_vocab_cross_entropy


def _vocab_group(model, weight):
    # The model group spans TP × GTP × PP. Vocabulary collectives must stay within one stage.
    if (model.pg_collection.pp.size() == 1
            and model.tp_group is parallel_state.get_tensor_model_parallel_group(False)
            and weight.group is parallel_state.get_gtp_weight_remat_group(False)):
        group = parallel_state.get_model_parallel_group(False)
        if group is not None and group.size() == model.tp_group.size() * weight.group.size():
            return group
    return None


def configure_model(model, args):
    config = model.config
    if ((not model.share_embeddings_and_output_weights and not getattr(args, 'gtp_shard_vocab', False))
            or model.split_vocab_embedding
            or config.mtp_num_layers or config.defer_embedding_wgrad_compute
            or config.cuda_graph_impl not in (None, 'none')
            or config.fp8 or getattr(config, 'fp4', None) or config.quant_recipe
            or config.transformer_impl == 'inference_optimized'
            or args.enable_vocab_parallel or args.parallel_linear_impl
            or args.schedule_method == 'dualpipev'
            or args.use_torch_fsdp2 or args.use_megatron_fsdp
            # A tied weight can be read before its owner's parameter-gather hook.
            or getattr(args, 'overlap_param_gather', False)):
        return
    if not (model.pre_process or model.post_process):
        return
    embedding = model.embedding.word_embeddings if model.pre_process else None
    output = model.output_layer if model.post_process else None
    if ((embedding is not None and type(embedding) is not VocabParallelEmbedding)
            or (output is not None and type(output) is not ColumnParallelLinear)):
        return
    output_weight = None
    if output is not None:
        output_weight = (model.shared_embedding_or_output_weight()
                         if model.share_embeddings_and_output_weights else output.weight)
    weights = [embedding.weight] if embedding is not None else []
    if output is not None and (embedding is None or output_weight is not embedding.weight):
        weights.append(output_weight)
    if any(not getattr(weight, 'is_gtp_weight_remat', False) or weight.group.size() <= 1
           for weight in weights):
        return

    bound = getattr(args, 'gtp_vocab_token_bound', 0)
    if bound < 0:
        raise ValueError('--gtp-vocab-token-bound must be nonnegative')
    for weight in weights:
        configure_vocab_gradient(weight, config.calculate_per_token_loss)
    if embedding is not None:
        embedding._gtp_local_vocab = True
        embedding._gtp_vocab_token_bound = bound or None
    if output is not None:
        output._gtp_local_vocab = True
        output._gtp_vocab_group = _vocab_group(model, output_weight)
        output._gtp_vocab_token_bound = bound or None
        # Pipelined microbatches would retain multiple score buffers simultaneously.
        output._gtp_cache_logits = (
            model.pg_collection.pp.size() == 1 and args.schedule_method == 'vanilla'
            and not config.overlap_moe_expert_parallel_comm and not config.hybrid_context_parallel
            and config.recompute_granularity is None and not config.fine_grained_activation_offloading
            and not config.cpu_offloading
        )
        # The full-logits fallback already gathers the weight through autograd.
        output.gtp_remat_size = 1
        output.gradient_accumulation_fusion = False


def model_init_wrapper(original):
    @wraps(original)
    def init(model, *args, **kwargs):
        original(model, *args, **kwargs)
        configure_model(model, get_args())
    return init


def _training_forward(module):
    return module.training and torch.is_grad_enabled() and not InferenceMode.is_active()


def embedding_forward_wrapper(original):
    @wraps(original)
    def forward(embedding, input_):
        if not getattr(embedding, '_gtp_local_vocab', False):
            return original(embedding, input_)
        configure_vocab_gradient(embedding.weight, embedding.config.calculate_per_token_loss)
        capacity = embedding._gtp_vocab_token_bound if _training_forward(embedding) else None
        return lookup_shard(embedding, input_, capacity=capacity)
    return forward


def _materialize(weight, rows):
    if not getattr(weight, 'is_gtp_weight_remat', False):
        return weight
    full = gather_from_sequence_parallel_region(weight.view_as(weight), group=weight.group)
    return full[:rows]


def output_forward_wrapper(original):
    @wraps(original)
    def forward(layer, input_, weight=None, runtime_gather_output=None, *, vocab_labels=None):
        if not getattr(layer, '_gtp_local_vocab', False):
            return original(layer, input_, weight=weight, runtime_gather_output=runtime_gather_output)
        if weight is None:
            weight = layer.weight
        rows = layer.output_size_per_partition
        if getattr(weight, 'is_gtp_weight_remat', False):
            configure_vocab_gradient(weight, layer.config.calculate_per_token_loss)
        if vocab_labels is None:
            return original(layer, input_, weight=_materialize(weight, rows),
                            runtime_gather_output=runtime_gather_output)
        first, count = local_vocab_range(weight, layer.tp_group.rank() * rows, rows)
        training = _training_forward(layer)
        loss = local_vocab_cross_entropy(
            input_, weight.view_as(weight), vocab_labels, tp_group=layer.tp_group,
            remat_group=weight.group, vocab_start=first, valid_rows=count,
            sequence_parallel=layer.sequence_parallel, reduce_hidden_grad=not layer.disable_grad_reduce,
            token_capacity=layer._gtp_vocab_token_bound if training else None, vocab_group=layer._gtp_vocab_group,
            cache_logits=training and getattr(layer, '_gtp_cache_logits', False),
        )
        return loss, None
    return forward


def _training_loss(*, hidden_states, output_layer, output_weight, labels, **unused):
    return output_layer(hidden_states, weight=output_weight, vocab_labels=labels)[0]


def _with_full_weight(processor):
    @wraps(processor)
    def process(*, output_layer, output_weight, **kwargs):
        full_weight = _materialize(output_weight, output_layer.output_size_per_partition)
        return processor(output_layer=output_layer, output_weight=full_weight, **kwargs)
    return process


def postprocess_wrapper(original):
    @wraps(original)
    def postprocess(model, *args, **kwargs):
        if getattr(getattr(model, 'output_layer', None), '_gtp_local_vocab', False):
            if kwargs.get('output_processor') is not None:
                kwargs['output_processor'] = _with_full_weight(kwargs['output_processor'])
            elif (not args and kwargs.get('labels') is not None
                  and not kwargs.get('runtime_gather_output') and model.parallel_output
                  and kwargs.get('inference_context') is None and not InferenceMode.is_active()
                  and not model.config.use_mup and not model.config.cross_entropy_loss_fusion
                  and not has_config_logger_enabled(model.config)):
                kwargs['output_processor'] = _training_loss
        return original(model, *args, **kwargs)
    return postprocess


def register_patches(manager):
    gpt = 'megatron.core.models.gpt.gpt_model.GPTModel'
    layers = 'megatron.core.tensor_parallel.layers'
    manager.register_patch(gpt + '.__init__', model_init_wrapper, apply_wrapper=True)
    manager.register_patch(gpt + '._postprocess', postprocess_wrapper, apply_wrapper=True)
    manager.register_patch(layers + '.VocabParallelEmbedding.forward', embedding_forward_wrapper, apply_wrapper=True)
    manager.register_patch(layers + '.ColumnParallelLinear.forward', output_forward_wrapper, apply_wrapper=True)
    manager.register_patch('megatron.core.distributed.param_and_grad_buffer._ParamAndGradBucketGroup.start_grad_sync',
                           start_grad_sync_wrapper, apply_wrapper=True)
