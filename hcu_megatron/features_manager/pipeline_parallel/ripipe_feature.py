# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from argparse import SUPPRESS, ArgumentParser

from ..feature import AbstractFeature


def _bubble_layer_limit(args):
    """Return a block checkpoint limit covering every local decoder layer.

    The block loop visits only layers present in the current chunk. Using the
    largest chunk as a shared limit also handles short and empty stages.
    """
    pp = args.pipeline_model_parallel_size
    per_rank = getattr(args, 'enable_recompute_layers_per_pp_rank', False)
    layout = getattr(args, 'pipeline_model_parallel_layout', None)
    if layout is not None:
        from megatron.core.transformer.enums import LayerType
        from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

        if not isinstance(layout, PipelineParallelLayerLayout):
            layout = PipelineParallelLayerLayout(layout, pp)
        reduce_rank = sum if per_rank else max
        return max(
            reduce_rank(chunk.count(LayerType.decoder) for chunk in rank)
            for rank in layout.layout
        )

    layers = getattr(args, 'num_layers_per_virtual_pipeline_stage', None)
    if layers is not None and not per_rank:
        return layers

    # Explicit VPP may assign different layer counts to the first/last ranks.
    rank_layers = [
        n for n in (args.decoder_first_pipeline_num_layers, args.decoder_last_pipeline_num_layers)
        if n is not None
    ]
    total = args.num_layers + int(args.account_for_embedding_in_pipeline_split) + int(
        args.account_for_loss_in_pipeline_split
    )
    if pp > len(rank_layers):
        rank_layers.append((total - sum(rank_layers)) // (pp - len(rank_layers)))
    return max(rank_layers) if per_rank else max(rank_layers) // args.virtual_pipeline_model_parallel_size


class RiPipeFeature(AbstractFeature):

    def __init__(self):
        super().__init__('schedule-method')

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title='ripipe')
        # Accept the spelling used in older RiPipe examples. Megatron must
        # derive virtual_pipeline_model_parallel_size itself during validation.
        group.add_argument('--virtual-pipeline-model-parallel-size', type=int,
                           dest='num_virtual_stages_per_pipeline_rank', default=SUPPRESS,
                           help='Alias for --num-virtual-stages-per-pipeline-rank.')
        group.add_argument('--recompute-in-bubble', action='store_true',
                           help='use bubble to do recompute to reduce memory')
        group.add_argument('--recompute-in-advance', action='store_true',
                           help='Recompute before backward. Requires interleaved pipeline parallelism '
                                'and full/block recomputation.')

    def pre_validate_args(self, args):
        return args

    def validate_args(self, args):
        bubble = getattr(args, 'recompute_in_bubble', False)
        advance = getattr(args, 'recompute_in_advance', False)
        if getattr(args, 'schedule_method', None) != 'ripipe':
            if bubble or advance:
                raise ValueError('RiPipe recomputation requires --schedule-method ripipe')
            return args
        if bool(bubble) == bool(advance):
            raise ValueError('Choose exactly one of --recompute-in-bubble and --recompute-in-advance')

        # Megatron resolves all three mutually exclusive VPP options before this hook.
        vpp = getattr(args, 'virtual_pipeline_model_parallel_size', None)
        if args.pipeline_model_parallel_size <= 1 or not vpp or vpp <= 1:
            raise ValueError('RiPipe requires interleaved pipeline parallelism (PP > 1 and VPP > 1)')

        # TE low-precision checkpointing and swap attention bypass the RiPipe hook.
        for option in ('fp8', 'fp4', 'swap_attention', 'distribute_saved_activations',
                       'overlap_moe_expert_parallel_comm'):
            if getattr(args, option, None):
                raise ValueError(f"RiPipe does not support --{option.replace('_', '-')}")

        # Feature-specific validation and argument adjustments.
        if getattr(args, 'recompute_in_advance', False):
            # Check incompatible features.
            incompatible_features_for_advance = []
            if getattr(args, 'recompute_method', None) == "uniform":
                incompatible_features_for_advance.append("uniform recompute")
            if getattr(args, 'recompute_granularity', None) == 'selective':
                incompatible_features_for_advance.append("selective recompute")
            if getattr(args, 'adaptive_selective_recompute', False):
                incompatible_features_for_advance.append("adaptive selective recompute")
            if not getattr(args, 'align_grad_reduce', True):
                incompatible_features_for_advance.append("no-align-grad-reduce")
            if not getattr(args, 'overlap_p2p_comm', True):
                incompatible_features_for_advance.append("no-overlap-p2p-communication")
            
            if incompatible_features_for_advance:
                incompatible_str = ", ".join(incompatible_features_for_advance)
                raise AssertionError(f'--recompute-in-advance is not compatible with {incompatible_str}')
            
            layers_per_stage = getattr(args, 'num_layers_per_virtual_pipeline_stage', None)
            if layers_per_stage is not None and layers_per_stage != 1:
                raise ValueError(
                    '--recompute-in-advance requires --num-layers-per-virtual-pipeline-stage 1 '
                    'when specifying the layer count directly.'
                )
            if getattr(args, 'recompute_num_layers', None) != 1:
                raise ValueError('Set --recompute-num-layers 1 to enable --recompute-in-advance')
            # Ensure recompute_granularity is set to "full" for riPipe to work properly
            args.recompute_granularity = "full"
            args.recompute_method = "block"
            # Ensure recompute_modules includes 'mlp' for riPipe to work properly
            if getattr(args, 'recompute_modules', None) is None:
                args.recompute_modules = ['mlp']
            elif 'mlp' not in args.recompute_modules:
                args.recompute_modules.append('mlp')
            
        if getattr(args, 'recompute_in_bubble', False):
            # Check incompatible features.
            incompatible_features_for_bubble = []
            if getattr(args, 'recompute_method', None) == "uniform":
                incompatible_features_for_bubble.append("uniform recompute")
            if getattr(args, 'recompute_method', None) == "block":
                incompatible_features_for_bubble.append("block recompute")
            if getattr(args, 'recompute_granularity', None) == 'selective':
                incompatible_features_for_bubble.append("selective recompute")
            if getattr(args, 'adaptive_selective_recompute', False):
                incompatible_features_for_bubble.append("adaptive selective recompute")
            if not getattr(args, 'align_grad_reduce', True):
                incompatible_features_for_bubble.append("no-align-grad-reduce")
            if not getattr(args, 'overlap_p2p_comm', True):
                incompatible_features_for_bubble.append("no-overlap-p2p-communication")
            # Check MoE-related features.
            if hasattr(args, 'recompute_modules') and args.recompute_modules:
                if 'moe_act' in args.recompute_modules:
                    incompatible_features_for_bubble.append("--moe-adaptive-recompute-activation")
                if 'experts' in args.recompute_modules or 'moe' in args.recompute_modules:
                    incompatible_features_for_bubble.append("--moe-layer-recompute")
            
            if incompatible_features_for_bubble:
                incompatible_str = ", ".join(incompatible_features_for_bubble)
                raise AssertionError(f'--recompute-in-bubble is not compatible with {incompatible_str}')
            
            # Feature-specific validation.
            if getattr(args, 'recompute_num_layers', None):
                raise AssertionError('recompute_num_layers must be None or 0 when using recompute_in_bubble')
            if not getattr(args, 'prefetch', False):
                # Following is a trick to realize bubble recomputation. We first enable all recomputation,
                # and then disable recomputation for all layers except the ones chosen for bubble recomputation.
                args.recompute_granularity = "full"
                args.recompute_method = "block"
            args.recompute_num_layers = _bubble_layer_limit(args)
            # Ensure recompute_modules includes 'mlp' for riPipe to work properly
            if getattr(args, 'recompute_modules', None) is None:
                args.recompute_modules = ['mlp']
            elif 'mlp' not in args.recompute_modules:
                args.recompute_modules.append('mlp')

        return args

    def register_patches(self, patch_manager, args):
        # Handle ripipe-specific patches
        if args.schedule_method == "ripipe":
            # Only register the patch if either recompute_in_advance or recompute_in_bubble is enabled
            if getattr(args, 'recompute_in_advance', False) or getattr(args, 'recompute_in_bubble', False):
                from hcu_megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
                from hcu_megatron.core.tensor_parallel.random import checkpoint_wrapper

                patch_manager.register_patch(
                    'megatron.core.tensor_parallel.random.checkpoint', checkpoint_wrapper, apply_wrapper=True
                )
                patch_manager.register_patch(
                    'megatron.core.distributed.distributed_data_parallel.DistributedDataParallel._make_backward_post_hook',
                    DistributedDataParallel._make_backward_post_hook)
