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


@pytest.mark.parametrize('mode', ['bubble', 'advance'])
@pytest.mark.parametrize('modules', [None, [], ['core_attn'], ['mlp']])
def test_full_recompute_preserves_module_selection(mode, modules):
    expected = None if modules is None else modules.copy()
    args = RiPipeFeature().validate_args(_args(mode, recompute_modules=modules))
    assert args.recompute_modules == expected
    assert modules == expected


@pytest.mark.parametrize('mode', ['bubble', 'advance'])
def test_ripipe_rejects_selective_recompute(mode):
    with pytest.raises(AssertionError, match='selective recompute'):
        RiPipeFeature().validate_args(_args(mode, recompute_granularity='selective'))


def test_only_advance_accepts_explicit_block_recompute():
    options = dict(recompute_granularity='full', recompute_method='block')
    with pytest.raises(AssertionError, match='block recompute'):
        RiPipeFeature().validate_args(_args('bubble', **options))
    args = RiPipeFeature().validate_args(_args('advance', **options))
    assert args.recompute_method == 'block' and args.recompute_num_layers == 1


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


@pytest.mark.parametrize('schedule', ['vanilla', 'dualpipev', 'seq1f1b', 'interleaved_seq1f1b', 'zb_h1'])
def test_disabled_ripipe_is_inert(schedule):
    from unittest.mock import Mock

    feature = RiPipeFeature()
    args = Namespace(schedule_method=schedule, recompute_method='block', recompute_num_layers=2)
    before = vars(args).copy()
    patches = Mock()
    feature.register_patches(patches, args)
    feature.validate_args(args)
    assert before == vars(args)
    patches.register_patch.assert_not_called()


def test_failed_schedule_releases_state(monkeypatch):
    from contextlib import contextmanager

    from hcu_megatron.core.pipeline_parallel import ripipe_schedules as ri
    from hcu_megatron.core.tensor_parallel.checkpoint_manager import PipelineCheckpointManager

    config = Namespace(grad_sync_func='grad', param_sync_func='param')
    manager = PipelineCheckpointManager(2)
    monkeypatch.setattr(PipelineCheckpointManager, 'instance', manager)
    monkeypatch.setattr(ri, 'get_model_config', lambda model: config)
    rank = ri.parallel_state.get_virtual_pipeline_model_parallel_rank()
    active = []

    @contextmanager
    def no_sync():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    def fail(*args):
        args[-1].enter_context(no_sync())
        config.grad_sync_func = config.param_sync_func = None
        ri.parallel_state.set_virtual_pipeline_model_parallel_rank(1)
        manager.open_ri_pipe = manager.do_pre_recompute = True
        manager.disable_recompute()
        manager.add_recompute(lambda: None)
        manager.batch_fin(0)
        manager.add_recompute(lambda: None)
        raise RuntimeError('failed step')

    monkeypatch.setattr(ri, '_run_ripipe', fail)
    with pytest.raises(RuntimeError, match='failed step'):
        ri.forward_backward_ripipe_pipelining(
            forward_step_func=None, model=[None, None], data_iterator=[None, None],
            num_microbatches=8, seq_length=16, micro_batch_size=1
        )
    assert not active and not manager.open_ri_pipe and not manager.do_pre_recompute
    assert manager.chunk_do_recompute and not manager.checkpoint_list and not any(manager.chunk_list)
    assert ri.parallel_state.get_virtual_pipeline_model_parallel_rank() == rank
    assert (config.grad_sync_func, config.param_sync_func) == ('grad', 'param')


def test_checkpoint_replay_restores_rng_on_failure(monkeypatch):
    import torch
    from megatron.core.tensor_parallel import random as mcore_rng
    from hcu_megatron.core.tensor_parallel import random as ri_rng
    from hcu_megatron.core.tensor_parallel.checkpoint_manager import PipelineCheckpointManager

    manager = PipelineCheckpointManager()
    monkeypatch.setattr(PipelineCheckpointManager, 'instance', manager)
    manager.open_ri_pipe = manager.do_pre_recompute = True
    for mod in (ri_rng, mcore_rng):
        monkeypatch.setattr(mod, '_get_all_rng_states', lambda: (torch.get_rng_state(),))
        monkeypatch.setattr(mod, '_set_all_rng_states', torch.set_rng_state)

    samples = []

    def forward(x):
        samples.append(torch.rand(1))
        if len(samples) > 1:
            raise RuntimeError('replay failure')
        return x.square()

    with torch.random.fork_rng(devices=[]):
        ri_rng.checkpoint_wrapper(forward)(forward, False, torch.ones(1, requires_grad=True))
        manager.batch_fin(0)
        state = torch.get_rng_state()
        with pytest.raises(RuntimeError, match='replay failure'):
            manager.recompute_next(0)
        assert torch.equal(state, torch.get_rng_state())
        assert torch.equal(samples[0], samples[1])


@pytest.mark.parametrize('option', ['fp8', 'fp4', 'swap_attention', 'distribute_saved_activations',
                                    'overlap_moe_expert_parallel_comm'])
@pytest.mark.parametrize('mode', ['bubble', 'advance'])
def test_unsupported_checkpoint_paths_only_rejected_for_ripipe(mode, option):
    args = _args(mode, **{option: True})
    with pytest.raises(ValueError, match=option.replace('_', '-')):
        RiPipeFeature().validate_args(args)
    vanilla = Namespace(schedule_method='vanilla', **{option: True})
    assert RiPipeFeature().validate_args(vanilla) is vanilla


@pytest.mark.parametrize('schedule,bubble,advance', [
    ('ripipe', True, True), ('ripipe', False, False),
    ('vanilla', True, False), ('vanilla', False, True),
])
def test_invalid_ripipe_mode(schedule, bubble, advance):
    with pytest.raises(ValueError):
        RiPipeFeature().validate_args(_args('bubble', schedule_method=schedule,
                                           recompute_in_bubble=bubble, recompute_in_advance=advance))


def test_bubble_group_budget(monkeypatch):
    from hcu_megatron.core.pipeline_parallel import ripipe_schedules as ri

    monkeypatch.setattr(ri, 'get_args', lambda: Namespace(recompute_in_bubble=True))
    monkeypatch.setattr(ri.parallel_state, 'get_pipeline_model_parallel_rank', lambda: 0)
    # PP4/VPP2, 20 microbatches grouped by five; warmup has 6 + 5 slots.
    counts = ri.get_ripipe_recompute_count_params(20, 2, 11, 5)
    assert tuple(counts) == (2, 2, 1, 1)
    assert tuple(ri.get_ripipe_recompute_count_params(4, 2, 8, 4)) == (0, 0, 0, 0)
