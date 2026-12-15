# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from argparse import ArgumentParser, Namespace

import pytest

from hcu_megatron.features_manager.pipeline_parallel.ripipe_feature import RiPipeFeature


def _args(mode, **overrides):
    # RiPipe validation runs after Megatron resolves the virtual pipeline size.
    args = Namespace(
        schedule_method='ripipe',
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        num_layers=8,
        num_layers_per_virtual_pipeline_stage=None,
        num_virtual_stages_per_pipeline_rank=None,
        pipeline_model_parallel_layout=None,
        decoder_first_pipeline_num_layers=None,
        decoder_last_pipeline_num_layers=None,
        account_for_embedding_in_pipeline_split=False,
        account_for_loss_in_pipeline_split=False,
        recompute_in_bubble=mode == 'bubble',
        recompute_in_advance=mode == 'advance',
        recompute_num_layers=1 if mode == 'advance' else None,
    )
    vars(args).update(overrides)
    return args


@pytest.mark.parametrize('mode', ['bubble', 'advance'])
@pytest.mark.parametrize('options,limit', [
    (dict(num_layers_per_virtual_pipeline_stage=1), 1),
    (dict(num_virtual_stages_per_pipeline_rank=2), 1),
    (dict(num_virtual_stages_per_pipeline_rank=2, num_layers=10, decoder_first_pipeline_num_layers=4), 2),
    (dict(num_virtual_stages_per_pipeline_rank=2, num_layers=10, decoder_last_pipeline_num_layers=4), 2),
    (dict(pipeline_model_parallel_layout='Et|t|t|t|t|t|t|tL'), 1),
    (dict(pipeline_model_parallel_layout='Ett|t|t|t|t|t|t|ttL', num_layers=10), 2),
    (dict(pipeline_model_parallel_layout='E|tt|t|t|t|t|tt|L'), 2),
])
def test_ripipe_partition(mode, options, limit):
    args = RiPipeFeature().validate_args(_args(mode, **options))
    assert args.recompute_num_layers == (limit if mode == 'bubble' else 1)
    assert args.recompute_method == 'block'
    assert args.recompute_granularity == 'full'
    assert args.num_layers_per_virtual_pipeline_stage == options.get('num_layers_per_virtual_pipeline_stage')


def test_bubble_rank_limit():
    args = _args('bubble', pipeline_model_parallel_layout='Ett|t|t|t|tt|t|t|tL',
                 num_layers=10, enable_recompute_layers_per_pp_rank=True)
    assert RiPipeFeature().validate_args(args).recompute_num_layers == 4


@pytest.mark.parametrize('mode', ['bubble', 'advance'])
@pytest.mark.parametrize('pp,vpp', [(1, 2), (4, None), (4, 1)])
def test_ripipe_requires_interleaving(mode, pp, vpp):
    with pytest.raises(ValueError, match='interleaved'):
        RiPipeFeature().validate_args(_args(mode, pipeline_model_parallel_size=pp,
                                            virtual_pipeline_model_parallel_size=vpp))


@pytest.mark.parametrize('options', [dict(recompute_num_layers=2), dict(num_layers_per_virtual_pipeline_stage=2)])
def test_advance_invalid_counts(options):
    with pytest.raises(ValueError, match='1'):
        RiPipeFeature().validate_args(_args('advance', **options))


def test_vpp_alias():
    parser = ArgumentParser()
    parser.add_argument('--num-virtual-stages-per-pipeline-rank', type=int)
    RiPipeFeature().register_args(parser)
    assert parser.parse_args(['--virtual-pipeline-model-parallel-size', '2']) == parser.parse_args(
        ['--num-virtual-stages-per-pipeline-rank', '2']
    )


def test_block_direct_layer_receives_micro_sp_idx(monkeypatch):
    """Only the first layer of a multi-layer Advance chunk is checkpointed."""
    from unittest.mock import Mock

    from hcu_megatron.core import recompute

    class Layer:
        def __init__(self):
            self.indices = []

        def __call__(self, hidden_states, micro_sp_idx, **kwargs):
            self.indices.append(micro_sp_idx)
            return hidden_states + 1, None

    monkeypatch.setattr(recompute, 'TransformerLayer', Layer)
    checkpoint = Mock(side_effect=lambda fn, distribute, *inputs: fn(*inputs))
    monkeypatch.setattr(recompute.tensor_parallel, 'checkpoint', checkpoint)
    monkeypatch.setattr(recompute, 'torch', Namespace(tensor=lambda values, **kwargs: values, int32=None))
    config = Namespace(recompute_method='block', recompute_num_layers=1, fp8=False,
                       fp4=False, distribute_saved_activations=False)
    block = Namespace(config=config, num_layers_per_pipeline_rank=2, layers=[Layer(), Layer()])
    result = recompute.checkpointed_forward(
        block, 0, None, None, None, None, None, None, False, micro_sp_idx=3
    )
    assert result == 2
    checkpoint.assert_called_once()
    # The tensor stub returns its input list on both execution paths.
    assert block.layers[0].indices == block.layers[1].indices == [[3]]
