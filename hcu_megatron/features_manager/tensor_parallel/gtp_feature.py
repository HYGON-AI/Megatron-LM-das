# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from argparse import ArgumentParser

from ..feature import AbstractFeature


class GTPFeature(AbstractFeature):
    def __init__(self):
        # Either vocabulary switch can enable the same set of wrappers.
        super().__init__('gtp', optimization_level=0)

    @staticmethod
    def _enabled(args):
        return getattr(args, 'gtp_shard_vocab', False) or getattr(args, 'gtp_shard_tied_vocab', False)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--gtp-shard-vocab', action='store_true',
            help='Use local GTP weight shards for GPT embedding and cross entropy.',
        )
        group.add_argument(
            '--gtp-shard-tied-vocab', action='store_true',
            help='Enable local GTP vocabulary operations only for tied input and output weights.',
        )
        group.add_argument(
            '--gtp-vocab-token-bound', type=int, default=0,
            help='Token capacity per GTP rank and microbatch, after CP and before SP. '
                 'Use zero to negotiate the maximum across GTP ranks.',
        )

    def validate_args(self, args):
        if self._enabled(args) and getattr(args, 'gtp_vocab_token_bound', 0) < 0:
            raise ValueError('--gtp-vocab-token-bound must be nonnegative')
        return args

    def register_patches(self, patch_manager, args):
        if not self._enabled(args):
            return

        from hcu_megatron.core.distributed.param_and_grad_buffer import gtp_start_grad_sync_wrapper
        from hcu_megatron.core.models.gpt.gpt_model import (
            gtp_model_init_wrapper,
            gtp_model_postprocess_wrapper,
        )
        from hcu_megatron.core.tensor_parallel.layers import (
            gtp_vocab_embedding_forward_wrapper,
            gtp_column_parallel_linear_forward_wrapper,
        )

        patch_manager.register_patch(
            'megatron.core.models.gpt.gpt_model.GPTModel.__init__',
            gtp_model_init_wrapper, apply_wrapper=True,
        )
        patch_manager.register_patch(
            'megatron.core.models.gpt.gpt_model.GPTModel._postprocess',
            gtp_model_postprocess_wrapper, apply_wrapper=True,
        )
        patch_manager.register_patch(
            'megatron.core.tensor_parallel.layers.VocabParallelEmbedding.forward',
            gtp_vocab_embedding_forward_wrapper, apply_wrapper=True,
        )
        patch_manager.register_patch(
            'megatron.core.tensor_parallel.layers.ColumnParallelLinear.forward',
            gtp_column_parallel_linear_forward_wrapper, apply_wrapper=True,
        )
        patch_manager.register_patch(
            'megatron.core.distributed.param_and_grad_buffer._ParamAndGradBucketGroup.start_grad_sync',
            gtp_start_grad_sync_wrapper, apply_wrapper=True,
        )
