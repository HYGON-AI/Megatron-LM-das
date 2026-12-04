# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
from typing import Optional
from functools import wraps
import warnings

import torch
import copy

from megatron.core import tensor_parallel
from megatron.core.inference.utils import InferenceMode
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_utils import maybe_skip_or_early_return_by_cudagraph
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAllGatherTokenDispatcher,
    MoEAlltoAllTokenDispatcher,
    MoEFlexTokenDispatcher,
)
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.moe.moe_layer import (
    HAVE_TE,
    te_checkpoint,
    MoESubmodules,
    _RecordExpertDgradCompletion,
    _RegisterDelayedWgradForExperts,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import internal_api

from hcu_megatron.training.arguments import get_adaptor_args


def moe_layer_init_wrapper(moe_layer_init_func):
    """Initialize recompute dispatchers and optional echo expert slots together."""
    @wraps(moe_layer_init_func)
    def wrapper(
        self,
        config: TransformerConfig,
        submodules: Optional[MoESubmodules] = None,
        layer_number: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        name: str | None = None,
    ):
        eplb_enabled = getattr(config, 'moe_enable_ultraep', False)

        if eplb_enabled:
            from hcu_megatron.core.transformer.moe.eplb_manager import (
                HAVE_EPLB,
                get_or_create_eplb_manager,
            )

            if not HAVE_EPLB:
                raise ImportError(
                    "moe_enable_ultraep=True but ultra_ep could not be imported."
                )
            # Create EPLBManager before the original init so we know
            # num_local_physical_experts. Derive ep_group from parallel_state
            # because self.ep_group is not yet set at this point.
            from megatron.core import parallel_state
            ep_group = parallel_state.get_expert_model_parallel_group()
            eplb_manager = get_or_create_eplb_manager(config=config, ep_group=ep_group)

        echo_enabled = getattr(config, "moe_enable_echo", False)
        orig_num_moe_experts = config.num_moe_experts
        num_echo = config.moe_num_echo_experts if echo_enabled else 0
        try:
            if echo_enabled:
                # Both upstream initialization and recompute dispatchers need echo slots.
                object.__setattr__(config, "num_moe_experts", orig_num_moe_experts + num_echo)
            moe_layer_init_func(
                self,
                config,
                submodules=submodules,
                layer_number=layer_number,
                pg_collection=pg_collection,
                is_mtp_layer=is_mtp_layer,
                name=name,
            )

            self.experts_recompute = (
                config.recompute_granularity == 'selective' and "experts" in config.recompute_modules
            )

            self.router_recompute = (
                config.recompute_granularity == 'selective' and "router" in config.recompute_modules
            )

            # Initialize token dispatcher
            if get_adaptor_args().integrate_recompute_to_ep_comm_overlap:
                if config.moe_token_dispatcher_type == "allgather":
                    self.recompute_token_dispatcher = MoEAllGatherTokenDispatcher(
                        self.num_local_experts,
                        self.local_expert_indices,
                        config=self.config,
                        pg_collection=pg_collection,
                    )
                elif config.moe_token_dispatcher_type == "alltoall":
                    self.recompute_token_dispatcher = MoEAlltoAllTokenDispatcher(
                        self.num_local_experts,
                        self.local_expert_indices,
                        config=self.config,
                        pg_collection=pg_collection,
                    )
                elif config.moe_token_dispatcher_type == "flex":
                    self.recompute_token_dispatcher = MoEFlexTokenDispatcher(
                        self.num_local_experts,
                        self.local_expert_indices,
                        config=self.config,
                        pg_collection=pg_collection,
                    )
        finally:
            if echo_enabled:
                # Restore home-only dimensions even if initialization fails.
                object.__setattr__(config, "num_moe_experts", orig_num_moe_experts)

        self.eplb_enabled = eplb_enabled
        self.eplb_manager = None

        if self.eplb_enabled:
            self.eplb_manager = eplb_manager
            self.num_local_physical_experts = (
                self.eplb_manager.num_local_physical_experts
            )
            self.num_global_physical_experts = (
                self.eplb_manager.num_global_physical_experts
            )
            self.local_physical_expert_indices = (
                self.eplb_manager.local_physical_expert_indices
            )
            self._eplb_grad_reduce_event_handles = {}
            self._eplb_weight_sync_event_handle = None
            self._eplb_master_ptrs_registered = False

            # Inject instance methods.
            import types
            self._eplb_register_redundant_experts = types.MethodType(
                _eplb_register_redundant_experts, self
            )
            self._eplb_register_master_experts = types.MethodType(
                _eplb_register_master_experts, self
            )
            self._eplb_start_grad_reduce = types.MethodType(
                _eplb_start_grad_reduce, self
            )
            self._eplb_finish_grad_reduce = types.MethodType(
                _eplb_finish_grad_reduce, self
            )
            self._eplb_register_master_grad_ready = types.MethodType(
                _eplb_register_master_grad_ready, self
            )

            # Phase 1: create replica weight params backed by UltraEP buffers
            # and extend linear_fc1/fc2.num_gemms to num_local_physical_experts.
            adaptive = getattr(config, 'moe_ultraep_adaptive', False)
            baseline_state = _capture_expert_execution_state(self) if adaptive else None
            self._eplb_register_redundant_experts()
            if adaptive:
                self.eplb_manager.register_adaptive_layer(
                    self, baseline_state, _capture_expert_execution_state(self)
                )
            # Phase 2 (_eplb_register_master_experts) called lazily after DDP init.

        else:
            self.num_local_physical_experts = self.num_local_experts
            self.num_global_physical_experts = self.config.num_moe_experts
            self.local_physical_expert_indices = self.local_expert_indices

        if not echo_enabled:
            return

        # Router rebuild: use home-only config (self.config already restored above).
        from megatron.core.transformer.moe.router import TopKRouter
        new_router = TopKRouter(
            config=self.config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
        )
        if hasattr(new_router, "set_layer_number") and self.layer_number is not None:
            new_router.set_layer_number(self.layer_number)
        self.router = new_router

        ep_size = self.ep_group.size()
        num_local_home = orig_num_moe_experts // ep_size
        K = num_echo // ep_size
        self.home_expert_indices = list(range(num_local_home))
        self.echo_expert_indices = list(range(num_local_home, num_local_home + K))

        from hcu_megatron.core.transformer.moe.experts import (
            _grouped_mlp_free_expert_parameters,
        )
        _grouped_mlp_free_expert_parameters(self.experts, self.echo_expert_indices)

        for module_name in ("linear_fc1", "linear_fc2"):
            layer = getattr(self.experts, module_name)
            ref_w = getattr(layer, "weight0")
            for i in self.echo_expert_indices:
                dummy = torch.empty(ref_w.shape, dtype=ref_w.dtype, device=ref_w.device)
                # Give TE's GroupedLinear backward the attrs it expects
                # (grad-accumulation fusion path).
                dummy.main_grad = torch.zeros(ref_w.shape, dtype=ref_w.dtype, device=ref_w.device)
                dummy.grad_added_to_main_grad = True
                setattr(layer, f"weight{i}", dummy)

        dispatch_type = getattr(config, 'moe_echo_expert_dispatch_type', 'alltoall')
        if dispatch_type == 'alltoall':
            from hcu_megatron.core.transformer.moe.token_dispatcher import (
                MoEElasticExpertDispatcher,
            )
            self.expert_dispatcher = MoEElasticExpertDispatcher(config, pg_collection)
        elif dispatch_type == 'deepep':
            from hcu_megatron.core.transformer.moe.token_dispatcher import (
                MoEDeepEPExpertDispatcher,
            )
            self.expert_dispatcher = MoEDeepEPExpertDispatcher(config, pg_collection)
        else:
            raise ValueError(f'Unsupported echo expert dispatch type: {dispatch_type}')
        self._echo_pg_collection = pg_collection
        self._echo_num_home_experts = orig_num_moe_experts
        self._echo_num_echo_experts = num_echo

        # Create dedicated CUDA stream for overlap (class variable, shared across layers).
        if config.moe_echo_expert_dispatch_overlap:
            from megatron.core.transformer.moe.moe_layer import MoELayer as UpstreamMoELayer
            if not hasattr(UpstreamMoELayer, 'moe_a2a_stream'):
                UpstreamMoELayer.moe_a2a_stream = torch.cuda.Stream()

    return wrapper


def _echo_dims(mlp):
    """(ep_group, ep_size, ep_rank, num_home_experts, num_echo_slots_per_rank)."""
    ep_group = mlp.ep_group
    ep_size = ep_group.size()
    return (
        ep_group,
        ep_size,
        ep_group.rank(),
        mlp._echo_num_home_experts,
        mlp._echo_num_echo_experts // ep_size,
    )


def echo_plan(mlp, probs, routing_map):
    """Build the echo offloading plan from a home-only router output.

    Issues collectives on the expert-parallel group (token-count all-gather and
    the plan broadcast), so the caller controls which stream they run on.

    Returns:
        (rerouting_map, rerouted_probs, expert_offloading_map)
    """
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

    from hcu_megatron.core.transformer.moe.offloading_planner import gen_offloading_plan

    ep_group, ep_size, ep_rank, num_experts, K = _echo_dims(mlp)

    tokens_per_expert_current = routing_map.sum(dim=0).to(torch.int32)
    gathered = gather_from_sequence_parallel_region(tokens_per_expert_current, group=ep_group)
    tokens_per_expert_per_ep = gathered.reshape(ep_size, num_experts)

    algo = getattr(mlp.config, "moe_echo_algorithm", "sinkhorn")
    if algo == "greedy":
        assignment = "approx_bin_packing" if K == 1 else "one_shot_greedy"
    elif algo == "auction":
        assignment = "auction"
    else:
        assignment = "sinkhorn"

    rerouting_map, rerouted_probs, expert_offloading_map = gen_offloading_plan(
        routing_map,
        probs,
        tokens_per_expert_per_ep,
        ep_rank,
        num_ep_ranks=ep_size,
        num_spare_experts_per_ep_rank=K,
        assignment_algorithm=assignment,
        ranks_per_node=getattr(mlp.config, "moe_echo_ranks_per_node", 8),
        ep_group=ep_group,
    )

    dump_dir = getattr(mlp.config, "moe_echo_dump_dir", None)
    if dump_dir:
        _echo_dump_plan(mlp, dump_dir, assignment, rerouting_map, expert_offloading_map)

    return rerouting_map, rerouted_probs, expert_offloading_map


def echo_route_and_plan(mlp, hidden_states, padding_mask=None):
    """Route once and build the echo offloading plan.

    Shared by the monolithic MoE forward and the fine-grained (EP A2A overlap)
    callables, so both paths reroute tokens over the home+echo expert layout
    the token dispatcher was built for.
    """
    probs, routing_map = mlp.route(hidden_states, padding_mask)
    return echo_plan(mlp, probs, routing_map)


def echo_install_expert_weights(mlp, expert_offloading_map, consumer_stream=None):
    """Dispatch home expert weights and install them on the local echo slots.

    Synchronous path: the expert-weight AlltoAll completes before the caller
    runs the experts. Metadata depends only on `expert_offloading_map`, so it is
    built once (one D2H sync) and reused for fc1 and fc2.

    `consumer_stream` must be set when the dispatch is issued on a stream other
    than the one running the expert GEMMs, so the caching allocator does not
    hand the dispatched weights' blocks out again while they are still in use.
    """
    from hcu_megatron.core.transformer.moe.experts import (
        _grouped_mlp_get_expert_weights,
        _grouped_mlp_set_expert_weights,
        echo_dispatch_home_weights,
    )

    meta = mlp.expert_dispatcher.preprocess(expert_offloading_map)
    for module_name in ("fc1", "fc2"):
        home_weights = _grouped_mlp_get_expert_weights(
            mlp.experts, module_name, mlp.home_expert_indices
        )
        home_weights = echo_dispatch_home_weights(
            home_weights, mlp.config.gradient_accumulation_fusion,
        )
        dispatched = mlp.expert_dispatcher.expert_dispatch(meta, *home_weights)
        if consumer_stream is not None:
            for weight in dispatched:
                if weight.numel() > 0:
                    weight.record_stream(consumer_stream)
        _grouped_mlp_set_expert_weights(
            mlp.experts, module_name, dispatched, mlp.echo_expert_indices
        )


_ECHO_OVERLAP_FALLBACK_WARNED = False


def echo_route_and_preprocess(
    mlp, hidden_states, padding_mask=None, is_recompute=False, metadata=None,
):
    """Echo-aware replacement of `route()` + `preprocess()`.

    Used by the fine-grained callables when `--overlap-moe-expert-parallel-comm`
    is on: the router emits a home-only routing map, while the token dispatcher
    is sized for home+echo experts, so the rerouted map must be used here.

    The echo expert-weight AlltoAll runs synchronously in this node, right
    before the token dispatch node.

    Stream placement matters here: the echo plan collectives and the expert
    weight AlltoAll use `pg_collection.ep`, which is the *same* process group
    (hence the same NCCL communicator) that `MoEAlltoAllTokenDispatcher` uses
    for the token AlltoAll. Under the fine-grained schedule the token AlltoAll
    is issued on the communication stream, so issuing echo's collectives on the
    computation stream would put two streams on one communicator: the relative
    order in which the device picks up the two streams' NCCL kernels is not the
    same on every rank, which mismatches the collectives and hangs. Therefore
    everything that touches the EP group is issued on the communication stream
    as well, keeping all EP-communicator traffic in a single, rank-consistent
    order. (`mlp.preprocess` only all-gathers on `tp_ep`, a different
    communicator, so it can stay on the computation stream.)
    """
    global _ECHO_OVERLAP_FALLBACK_WARNED
    if (
        getattr(mlp.config, "moe_echo_expert_dispatch_overlap", False)
        and not _ECHO_OVERLAP_FALLBACK_WARNED
    ):
        _ECHO_OVERLAP_FALLBACK_WARNED = True
        warnings.warn(
            "--moe-echo-expert-dispatch-overlap is ignored when "
            "--overlap-moe-expert-parallel-comm is enabled: the fine-grained "
            "schedule already overlaps the expert-parallel communication, so "
            "the echo expert weight dispatch runs synchronously."
        )

    from megatron.core.pipeline_parallel.utils import get_comm_stream

    probs, routing_map = mlp.route(hidden_states, padding_mask)

    comm_stream = get_comm_stream()
    if comm_stream is None:
        rerouting_map, rerouted_probs, expert_offloading_map = echo_plan(
            mlp, probs, routing_map
        )
        echo_install_expert_weights(mlp, expert_offloading_map)
    else:
        comp_stream = torch.cuda.current_stream()
        comm_stream.wait_stream(comp_stream)
        with torch.cuda.stream(comm_stream):
            # Produced on the computation stream, consumed here.
            probs.record_stream(comm_stream)
            routing_map.record_stream(comm_stream)
            rerouting_map, rerouted_probs, expert_offloading_map = echo_plan(
                mlp, probs, routing_map
            )
            echo_install_expert_weights(
                mlp, expert_offloading_map, consumer_stream=comp_stream
            )
        comp_stream.wait_stream(comm_stream)
        # Allocated on the communication stream, consumed on the computation
        # stream from here on.
        for tensor in (rerouting_map, rerouted_probs):
            tensor.record_stream(comp_stream)

    if metadata is not None:
        metadata.capture_echo_weights(mlp.experts, mlp.echo_expert_indices)
    return mlp.preprocess(
        hidden_states, rerouted_probs, rerouting_map,
        is_recompute=is_recompute, metadata=metadata,
    )


def moe_layer_forward_wrapper(moe_layer_foward_func):
    """Run echo routing when enabled; otherwise preserve the standard forward path."""
    @wraps(moe_layer_foward_func)
    def wrapper(
        self,
        hidden_states: torch.Tensor,
        intermediate_tensors=None,
        padding_mask: Optional[torch.Tensor] = None,
    ):
        if getattr(self, 'eplb_enabled', False) and getattr(self.eplb_manager, 'ultraep_active', True):
            return _ultraep_forward(self, hidden_states, padding_mask)

        if getattr(self.config, "moe_enable_echo", False):
            # Start shared experts before routing.
            shared_expert_output = None
            if hasattr(self, "shared_experts_compute"):
                shared_expert_output = self.shared_experts_compute(hidden_states)

            # Route ONCE, then build the offloading plan.
            rerouting_map, rerouted_probs, expert_offloading_map = echo_route_and_plan(
                self, hidden_states, padding_mask
            )

            # Expert-weight A2A — install dispatched weights on echo slots.
            if self.config.moe_echo_expert_dispatch_overlap:
                # ================================================================
                # True overlap mode (Loong-style):
                #   Default stream: [home fc1 GEMM] ∥ moe_a2a stream: [fc1 A2A]
                #                          ↓
                #                    [wait event] → [echo fc1 GEMM]
                #   Default stream: [home fc2 GEMM] ∥ moe_a2a stream: [fc2 A2A]
                #                          ↓
                #                    [wait event] → [echo fc2 GEMM]
                # ================================================================
                from megatron.core.transformer.moe.moe_layer import MoELayer as UpstreamMoELayer
                from hcu_megatron.core.transformer.moe.experts_overlap import (
                    _grouped_mlp_forward_with_dispatch_overlap,
                )

                # Preprocess expert offloading metadata once (one D2H sync); fc2
                # shares it and only differs in buffer_idx.
                fc1_meta = self.expert_dispatcher.preprocess(expert_offloading_map)
                fc2_meta = copy.copy(fc1_meta)
                fc1_meta.buffer_idx = 0
                fc2_meta.buffer_idx = 1

                # Token dispatch on default stream.
                hidden_states, probs = self.preprocess(hidden_states, rerouted_probs, rerouting_map)
                dispatched_input, probs = self.dispatch(hidden_states, probs)
                dispatched_input, tokens_per_expert, permuted_probs = \
                    self.token_dispatcher.dispatch_postprocess(dispatched_input, probs)

                # Create events for A2A synchronization.
                fc1_event = torch.cuda.Event()
                fc2_event = torch.cuda.Event()

                # Delegate to Loong-style overlap forward.
                output, mlp_bias = _grouped_mlp_forward_with_dispatch_overlap(
                    self.experts,
                    dispatched_input,
                    tokens_per_expert,
                    permuted_probs,
                    len(self.home_expert_indices),
                    self.home_expert_indices,
                    self.echo_expert_indices,
                    self.expert_dispatcher,
                    fc1_meta,
                    fc2_meta,
                    UpstreamMoELayer.moe_a2a_stream,
                    fc1_event,
                    fc2_event,
                )

                # Combine on default stream.
                output = self.token_dispatcher.combine_preprocess(output)
                output = self.combine(output)

            else:
                # Sync mode: expert A2A blocks token dispatch.
                echo_install_expert_weights(self, expert_offloading_map)

                # Standard forward path.
                hidden_states, probs = self.preprocess(hidden_states, rerouted_probs, rerouting_map)
                dispatched_input, probs = self.dispatch(hidden_states, probs)
                output, mlp_bias = self.routed_experts_compute(dispatched_input, probs)
                output = self.combine(output)

            output = self.postprocess(output, shared_expert_output)
            return output, mlp_bias

        if self.training and self.attn_tp_group.size() > 1 and not self.config.sequence_parallel:
            raise ValueError(
                "During training, performance may degrade if MoE and tensor parallelism"
                "are enabled without also enabling sequence parallelism."
            )

        def custom_forward_experts(dispatched_input, tokens_per_expert, permuted_probs):
            expert_output, mlp_bias = self.experts(dispatched_input, tokens_per_expert, permuted_probs)
            return expert_output, mlp_bias

        def custom_forward_router(hidden_states, padding_mask):
            probs, routing_map = self.route(hidden_states, padding_mask)
            return probs, routing_map

        if self.experts_recompute or self.router_recompute:
            assert intermediate_tensors is None, "intermediate_tensors should be None when recomputing experts or router"

            shared_expert_output = self.shared_experts_compute(hidden_states)

            residual = hidden_states
            if self.router_recompute:
                probs, routing_map = tensor_parallel.checkpoint(custom_forward_router, False, hidden_states, padding_mask)
            else:
                probs, routing_map = custom_forward_router(hidden_states, padding_mask)

            hidden_states, probs = self.preprocess(hidden_states, probs, routing_map)

            dispatched_input, probs = self.dispatch(hidden_states, probs)
            dispatched_input, tokens_per_expert, permuted_probs = (
                self.token_dispatcher.dispatch_postprocess(dispatched_input, probs)
            )
            if self.experts_recompute:
                expert_output, mlp_bias = tensor_parallel.checkpoint(custom_forward_experts, False, dispatched_input, tokens_per_expert, permuted_probs)
            else:
                expert_output, mlp_bias = custom_forward_experts(dispatched_input, tokens_per_expert, permuted_probs)

            assert mlp_bias is None, f"mlp_bias is not supported for {type(self.token_dispatcher)}"
            output = self.token_dispatcher.combine_preprocess(expert_output)

            output = self.combine(output)
            output = self.postprocess(output, shared_expert_output)
            return output, mlp_bias

        return moe_layer_foward_func(
            self,
            hidden_states=hidden_states,
            intermediate_tensors=intermediate_tensors,
            padding_mask=padding_mask,
        )

    return wrapper


class MoELayer():
    """Mixture of Experts layer.

    This layer implements a Mixture of Experts model, where each token is routed to a
    subset of experts. This implementation supports different token dispatching
    strategies such as All-to-All and All-Gather.
    """

    def get_token_dispatcher(self, is_recompute=False, metadata=None):
        if metadata is not None:
            return metadata.dispatcher
        if get_adaptor_args().integrate_recompute_to_ep_comm_overlap and is_recompute:
            return self.recompute_token_dispatcher

        return self.token_dispatcher

    @maybe_skip_or_early_return_by_cudagraph("preprocess")
    def preprocess(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor,
        is_recompute=False, metadata=None,
    ):
        """Preprocess token routing for dispatch.

        This method preprocesses the hidden states and routing probabilities for the token
        dispatcher.
        """
        # Latent-MoE + NVLS-inference shared-expert overlap: launch the shared
        # expert on its side stream BEFORE fc1_latent_proj so it sees the full
        # hidden_states. The corresponding join+add runs in postprocess after
        # fc2_latent_proj. Skipped on the training / NCCL paths.
        token_dispatcher = self.get_token_dispatcher(is_recompute, metadata)
        if (
            self.config.moe_latent_size
            and self.shared_expert_overlap
            and isinstance(token_dispatcher, NVLSAllGatherVDispatcher)
        ):
            stream = SharedExpertMLP.stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._latent_shared_expert_output = apply_module(self.shared_experts)(hidden_states)
        elif self.config.moe_latent_size:
            if self.shared_expert_overlap:
                if self.training:
                    raise AssertionError(
                        "Shared expert overlap with MoE latent projections is not supported "
                        "during training. Disable moe_shared_expert_overlap."
                    )
                raise AssertionError(
                    "Shared expert overlap with MoE latent projections requires the NVLS "
                    "inference dispatcher. Either disable moe_shared_expert_overlap or set "
                    "inference_moe_token_dispatcher_type='nvls'."
                )
        # Project the hidden_states from hidden dimension down to latent dimenion.
        if self.config.moe_latent_size:
            hidden_states, _ = self.fc1_latent_proj(hidden_states)
        hidden_states, probs = token_dispatcher.dispatch_preprocess(
            hidden_states, routing_map, probs
        )
        return hidden_states, probs

    def dispatch(self, hidden_states: torch.Tensor, probs: torch.Tensor, is_recompute=False, metadata=None):
        """Dispatches tokens to assigned expert ranks via communication.

        This method performs the actual communication (e.g., All-to-All) to distribute
        tokens and their associated probabilities to the devices hosting their assigned
        experts.
        """
        if self.config.overlap_dispatch_backward_with_experts_wgrad:
            hidden_states = _RegisterDelayedWgradForExperts.apply(self, hidden_states)
        return self.get_token_dispatcher(is_recompute, metadata).token_dispatch(hidden_states, probs)

    @internal_api
    def routed_experts_compute(self, hidden_states: torch.Tensor, probs: torch.Tensor, is_recompute=False, metadata=None):
        """Computes the output of the routed experts on the dispatched tokens.

        This method first post-processes the dispatched input to get permuted tokens
        for each expert. It then passes the tokens through the local experts.
        The output from the experts is preprocessed for the combine step.
        """
        token_dispatcher = self.get_token_dispatcher(is_recompute, metadata)
        if metadata is not None:
            metadata.install_echo_weights()
        if self.config.overlap_dispatch_backward_with_experts_wgrad:
            hidden_states = _RecordExpertDgradCompletion.apply(
                self._delayed_wgrad_event, hidden_states
            )
        dispatched_input, tokens_per_expert, permuted_probs = (
            token_dispatcher.dispatch_postprocess(hidden_states, probs)
        )
        if hasattr(self, "_inference_token_dispatcher") and InferenceMode.is_active():
            routing_map = token_dispatcher.routing_map
            expert_output, mlp_bias = apply_module(self.experts)(
                dispatched_input, tokens_per_expert, permuted_probs, routing_map=routing_map
            )
        else:
            # NCCL-EP zero-copy: experts write fc2 output and fc1 dgrad straight into the combine /
            # dispatch symm buffers. Passed only when set (non-TEGroupedMLP experts don't accept
            # these kwargs).
            output_buffer, grad_input_buffer = token_dispatcher.get_expert_zero_copy_buffers()
            expert_kwargs = {}
            if output_buffer is not None:
                expert_kwargs["output_buffer"] = output_buffer
            if grad_input_buffer is not None:
                expert_kwargs["grad_input_buffer"] = grad_input_buffer
            expert_output, mlp_bias = apply_module(self.experts)(
                dispatched_input, tokens_per_expert, permuted_probs, **expert_kwargs
            )
        assert mlp_bias is None, f"mlp_bias is not supported for {type(token_dispatcher)}"
        output = token_dispatcher.combine_preprocess(expert_output)

        return output, mlp_bias

    def combine(self, output: torch.Tensor, is_recompute=False, metadata=None):
        """Combines expert outputs via communication and adds shared expert output.

        This method uses the token dispatcher to combine the outputs from different
        experts (e.g., via an All-to-All communication).
        """
        output = self.get_token_dispatcher(is_recompute, metadata).token_combine(output)
        return output

    def postprocess(self, output: torch.Tensor, shared_expert_output: Optional[torch.Tensor], is_recompute=False, metadata=None):
        """Project the output back from latent dimension to hidden dimension after combine
        in latent dimension if needed. Combine expert output with shared_experts if needed.

        _latent_shared_expert_output is inference-only (latent-MoE + NVLS dispatcher with
        shared-expert overlap). It is populated in preprocess and joined here, after
        fc2_latent_proj, so the dimensions match the full hidden dim."""

        output = self.get_token_dispatcher(is_recompute, metadata).combine_postprocess(output)
        if self.config.moe_latent_size:
            output, _ = self.fc2_latent_proj(output)

        if shared_expert_output is not None:
            output = output + shared_expert_output
        elif (
            isinstance(self.token_dispatcher, NVLSAllGatherVDispatcher)
            and self._latent_shared_expert_output is not None
        ):
            # This codepath is for inference-only shared-expert overlap of latent MoEs.
            # Must happen post-fc2_latent_proj so dimensions match.
            torch.cuda.current_stream().wait_stream(SharedExpertMLP.stream)
            output = output + self._latent_shared_expert_output
            self._latent_shared_expert_output = None
        return output

    def router_and_preprocess(self, hidden_states: torch.Tensor, is_recompute=False,):
        """This method is a combined method of route and preprocess. Deprecated."""

        from hcu_megatron.core.models.gpt.fine_grained_callables import route_and_preprocess

        return route_and_preprocess(self, hidden_states, is_recompute=is_recompute)


def _echo_dump_plan(
    moe_layer,
    dump_dir,
    assignment,
    rerouting_map,
    expert_offloading_map,
):
    """Rank-local dump of per-layer echo plan ."""
    import os
    import torch
    import torch.distributed as dist

    ep_group = moe_layer.ep_group

    global_rank = dist.get_rank()
    ep_rank = ep_group.rank()
    ep_size = ep_group.size()

    layer_number = getattr(moe_layer, "layer_number", -1)

    if not hasattr(moe_layer, "_echo_dump_step"):
        moe_layer._echo_dump_step = 0

    step = moe_layer._echo_dump_step
    moe_layer._echo_dump_step = step + 1

    # Dump only first step per layer per rank (avoid huge disk churn).
    if step != 0:
        return

    os.makedirs(dump_dir, exist_ok=True)

    path = os.path.join(
        dump_dir,
        f"echo_global{global_rank}_ep{ep_rank}_"
        f"layer{layer_number}_step{step}_{assignment}.pt",
    )

    torch.save(
        {
            "assignment": assignment,
            "layer_number": layer_number,

            # Rank information
            "global_rank": global_rank,
            "ep_rank": ep_rank,
            "ep_size": ep_size,

            "rerouting_map_sum_per_expert":
                rerouting_map.sum(dim=0).detach().to("cpu"),

            "expert_offloading_map":
                expert_offloading_map.detach().to("cpu"),
        },
        path,
    )

    print(
        f"[moe_layer_forward_wrapper] dumped"
        f"global_rank={global_rank} "
        f"ep_rank={ep_rank}/{ep_size} "
        f"layer={layer_number} "
        f"algo={assignment} -> {path}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# UltraEP replica execution
# ---------------------------------------------------------------------------

class _EPLBReplicaGradReduceStartFunction(torch.autograd.Function):
    """Wraps the MoE input so its backward fires replica grad-reduce after MoE backward."""

    @staticmethod
    def forward(ctx, hidden_states, moe_layer, virtual_layer_id):
        ctx.moe_layer = moe_layer
        ctx.virtual_layer_id = virtual_layer_id
        return hidden_states

    @staticmethod
    def backward(ctx, grad_output):
        ctx.moe_layer._eplb_start_grad_reduce(virtual_layer_id=ctx.virtual_layer_id)
        return grad_output, None, None


class _EPLBReplicaGradReduceFinishFunction(torch.autograd.Function):
    """Finishes EPLB replica grad-reduce and registers master param grads as DDP-ready."""

    @staticmethod
    def forward(ctx, hidden_states, moe_layer, virtual_layer_id):
        ctx.moe_layer = moe_layer
        ctx.virtual_layer_id = virtual_layer_id
        return hidden_states

    @staticmethod
    def backward(ctx, grad_output):
        ctx.moe_layer._eplb_finish_grad_reduce(ctx.virtual_layer_id)
        ctx.moe_layer._eplb_register_master_grad_ready()
        return grad_output, None, None


class _EPLBWeightSyncFunction(torch.autograd.Function):
    """Re-syncs replica weights with masters during backward (no-recompute path)."""

    @staticmethod
    def forward(ctx, hidden_states, moe_layer, virtual_layer_id):
        ctx.moe_layer = moe_layer
        ctx.virtual_layer_id = virtual_layer_id
        return hidden_states

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.moe_layer.eplb_manager is not None:
            # Synchronize replica weights before the expert backward pass.
            ctx.moe_layer.eplb_manager.weight_sync(
                layer_id=ctx.virtual_layer_id,
                async_finish=False,
            )
        return grad_output, None, None


# ---------------------------------------------------------------------------
# Instance methods injected onto MoELayer
# ---------------------------------------------------------------------------

def _eplb_register_redundant_experts(self):
    """Phase 1: mark replica params and point them at UltraEP shared buffers.

    Called during __init__, BEFORE DDP/_ParamAndGradBuffer init.
    """
    num_local_master = self.eplb_manager.num_local_master_experts
    num_local_redundant = self.eplb_manager.num_local_redundant_experts
    num_local_physical = num_local_master + num_local_redundant
    expert_fc1_numel = self.eplb_manager.expert_fc1_numel
    expert_fc2_numel = self.eplb_manager.expert_fc2_numel

    local_replica_weight_buffers = [
        self.eplb_manager.local_replica_fc1_weight_buffer,
        self.eplb_manager.local_replica_fc2_weight_buffer,
    ]
    local_replica_grad_buffers = [
        self.eplb_manager.local_replica_fc1_grad_buffer,
        self.eplb_manager.local_replica_fc2_grad_buffer,
    ]

    from megatron.core.transformer.moe.experts import TEGroupedMLP
    assert isinstance(self.experts, TEGroupedMLP), (
        f"EPLB requires TEGroupedMLP experts, got {type(self.experts)}"
    )

    for module_idx, linear_module in enumerate(
        [self.experts.linear_fc1, self.experts.linear_fc2]
    ):
        expert_weight0 = getattr(linear_module, 'weight0', None)
        assert expert_weight0 is not None
        if module_idx == 0:
            assert expert_fc1_numel == expert_weight0.numel()
        else:
            assert expert_fc2_numel == expert_weight0.numel()
        module_shape = expert_weight0.shape

        local_replica_weight_buffer = local_replica_weight_buffers[module_idx]
        local_replica_grad_buffer = local_replica_grad_buffers[module_idx]

        # Mark master expert params for deferred DDP ready-registration.
        for expert_idx in range(num_local_master):
            master_weight = getattr(linear_module, f'weight{expert_idx}', None)
            assert master_weight is not None, (
                f"weight{expert_idx} not found in {linear_module}"
            )
            setattr(master_weight, 'is_eplb_master', True)
            master_weight._eplb_manager = self.eplb_manager

        # Point replica params at UltraEP's cross-layer shared buffers.
        # TEGroupedMLP allocates weight0..weight{num_local_master-1} during its
        # own __init__ (logical experts only).  Create replica slots here as
        # new Parameters backed directly by the UltraEP shared buffer rows.
        for expert_idx in range(num_local_master, num_local_physical):
            local_replica_offset = expert_idx - num_local_master
            replica_data = local_replica_weight_buffer[
                local_replica_offset
            ].view(module_shape)
            # Create a new Parameter whose storage IS the UltraEP buffer row.
            replica_weight = torch.nn.Parameter(replica_data, requires_grad=True)
            setattr(linear_module, f'weight{expert_idx}', replica_weight)
            setattr(replica_weight, 'is_eplb_replica', True)
            setattr(replica_weight, 'is_eplb_master', False)
            replica_weight.main_grad = local_replica_grad_buffer[
                local_replica_offset
            ].view(module_shape)
            # Ensure bias{expert_idx} exists so GroupedLinear.forward doesn't error.
            if not hasattr(linear_module, f'bias{expert_idx}'):
                dtype = expert_weight0.dtype
                device = expert_weight0.device
                setattr(
                    linear_module,
                    f'bias{expert_idx}',
                    torch.Tensor().to(dtype=dtype, device=device),
                )

        # Expand GroupedLinear's num_gemms so its forward loops over all physical
        # expert slots (masters + replicas).  This must happen after all weight{i}
        # and bias{i} attributes are set.
        linear_module.num_gemms = num_local_physical
        # Keep the logical count available to the checkpoint wrapper while the
        # runtime uses the physical count for forward execution.
        linear_module.num_local_master_experts = num_local_master

    self.experts.num_local_experts = num_local_physical
    self.experts.num_local_master_experts = num_local_master
    self._eplb_master_ptrs_registered = False

    # Update token_dispatcher(s) so they understand the physical expert space.
    # After reroute, routing_map last-dim = num_global_physical_experts and
    # num_local_tokens_per_expert has length num_global_physical, so every
    # dispatcher field that uses num_local_experts / num_experts /
    # local_expert_indices must be updated to the physical values.
    # sort_input_by_local_experts / restore_output_by_local_experts are index
    # tensors built at __init__ time from num_local_experts — they must also be
    # rebuilt with the physical count so that sort_chunks_by_idxs in
    # dispatch_postprocess/combine_preprocess gets a sorted_idxs of the right size.
    num_global_physical = self.eplb_manager.num_global_physical_experts
    physical_local_indices = self.eplb_manager.local_physical_expert_indices
    for dispatcher in filter(None, [
        getattr(self, 'token_dispatcher', None),
        getattr(self, 'recompute_token_dispatcher', None),
    ]):
        dispatcher.num_local_experts = num_local_physical
        dispatcher.num_experts = num_global_physical
        dispatcher.local_expert_indices = physical_local_indices

        # MoEFlexTokenDispatcher (deepep backend) uses DeepEP kernels for routing,
        # it does not have permute_idx_device or sort index tensors.
        if not isinstance(dispatcher, MoEFlexTokenDispatcher):
            dev = dispatcher.permute_idx_device
            input_chunk_idxs = torch.arange(
                num_global_physical * dispatcher.tp_size, device=dev
            )
            dispatcher.sort_input_by_local_experts = (
                input_chunk_idxs.reshape(-1, num_local_physical).T.ravel()
            )
            dispatcher.restore_output_by_local_experts = (
                input_chunk_idxs.reshape(num_local_physical, -1).T.ravel()
            )
        else:
            # Patch _DeepepManager so setup_metadata reshapes to physical expert dim.
            # After UltraEP reroute(), routing_map last-dim = num_global_physical,
            # but _DeepepManager was initialized with num_experts = num_global_logical.
            comm = getattr(dispatcher, '_comm_manager', None)
            if comm is not None:
                comm.num_experts = num_global_physical
                comm.num_local_experts = num_local_physical


def _eplb_register_master_experts(self):
    """Phase 2: pass master weight/grad pointers to the UltraEP runtime.

    MUST be called after DDP init (when main_grad has been assigned by
    _ParamAndGradBuffer). Safe to call multiple times — no-op after first call.
    """
    if self._eplb_master_ptrs_registered:
        return

    num_local_master = self.eplb_manager.num_local_master_experts
    master_fc1_weights, master_fc2_weights = [], []
    master_fc1_grads, master_fc2_grads = [], []

    for module_idx, linear_module in enumerate(
        [self.experts.linear_fc1, self.experts.linear_fc2]
    ):
        for expert_idx in range(num_local_master):
            master_weight = getattr(linear_module, f'weight{expert_idx}', None)
            assert master_weight is not None
            assert hasattr(master_weight, 'main_grad'), (
                f"weight{expert_idx}.main_grad missing — call after DDP init."
            )
            if module_idx == 0:
                master_fc1_weights.append(master_weight.data)
                master_fc1_grads.append(master_weight.main_grad)
            else:
                master_fc2_weights.append(master_weight.data)
                master_fc2_grads.append(master_weight.main_grad)

    # Register master parameter addresses with the native UltraEP runtime.
    self.eplb_manager.runtime.construct_local_master_ptr_pool(
        layer_id=self.layer_number,
        fc1_weights=master_fc1_weights,
        fc2_weights=master_fc2_weights,
        fc1_grads=master_fc1_grads,
        fc2_grads=master_fc2_grads,
    )
    self._eplb_master_ptrs_registered = True


def _eplb_start_grad_reduce(self, virtual_layer_id: int, async_finish: bool = True):
    # Reduce replica gradients for the current virtual layer.
    assert virtual_layer_id not in self._eplb_grad_reduce_event_handles, (
        "UltraEP Grad Reduce was launched twice for one virtual layer"
    )
    self._eplb_grad_reduce_event_handles[virtual_layer_id] = (
        self.eplb_manager.grad_reduce(
            layer_id=virtual_layer_id,
            async_finish=async_finish,
        )
    )


def _eplb_finish_grad_reduce(self, virtual_layer_id: int):
    event_handle = self._eplb_grad_reduce_event_handles.pop(
        virtual_layer_id, None
    )
    if event_handle is not None:
        wait_grad_reduce = getattr(
            self.eplb_manager.runtime, "wait_grad_reduce", None
        )
        if wait_grad_reduce is None:
            event_handle.current_stream_wait()
        else:
            wait_grad_reduce(event_handle, layer_id=virtual_layer_id)


def _eplb_register_master_grad_ready(self):
    """Register EPLB master expert grads as DDP-ready after replica grad-reduce."""
    for param in self.experts.parameters():
        if not getattr(param, 'is_eplb_master', False):
            continue
        bucket_group = getattr(param, '_ddp_bucket_group', None)
        if bucket_group is None:
            continue
        if not bucket_group.ddp_config.overlap_grad_reduce:
            continue
        bucket_group.register_grad_ready(param)


def _capture_expert_execution_state(layer):
    """Capture only execution metadata; never copy parameters or gradients."""
    objects = [
        (layer.experts, ('num_local_experts',)),
        (layer.experts.linear_fc1, ('num_gemms',)),
        (layer.experts.linear_fc2, ('num_gemms',)),
    ]
    for dispatcher in filter(None, [layer.token_dispatcher, getattr(layer, 'recompute_token_dispatcher', None)]):
        objects.append((dispatcher, (
            'num_local_experts', 'num_experts', 'local_expert_indices',
            'sort_input_by_local_experts', 'restore_output_by_local_experts',
        )))
    return [(obj, {key: getattr(obj, key) for key in keys if hasattr(obj, key)}) for obj, keys in objects]


def _ultraep_forward(
    self,
    hidden_states: torch.Tensor,
    padding_mask: Optional[torch.Tensor] = None,
):
    """Execute replica routing and communication while UltraEP is active."""
    # Lazily finalize master pointer registration after DDP init.
    if not self._eplb_master_ptrs_registered:
        self._eplb_register_master_experts()

    # Weight Sync reads master weights before TE's own forward pre-hook.
    # Finish lazy optimizer all-gathers before peers can read those weights.
    for linear in (self.experts.linear_fc1, self.experts.linear_fc2):
        hook = getattr(linear.weight0, '_eplb_forward_pre_hook', None)
        if hook is not None:
            hook(linear)

    # Allocate virtual layer ID OUTSIDE custom_forward so activation
    # recompute re-uses the same slot.
    virtual_layer_id = self.eplb_manager.allocate_microbatch_slot(
        self.layer_number
    )
    # Expose the most-recently-allocated virtual ID so the monitor hook can
    # read quota at the correct slot (quota is indexed by virtual_layer_id,
    # not by the 1-indexed real layer_number).
    self._eplb_last_virtual_layer_id = virtual_layer_id

    def custom_forward(hidden_states):
        # FinishFunction wraps input so its backward fires AFTER
        # StartFunction.backward (reverse order), ensuring grad_reduce
        # completes before DDP sees master grads as ready.
        hidden_states = _EPLBReplicaGradReduceFinishFunction.apply(
            hidden_states, self, virtual_layer_id
        )

        shared_expert_output = self.shared_experts_compute(hidden_states)
        probs, routing_map = self.route(hidden_states, padding_mask)

        # Update replica placement and kick off async weight sync.
        self.eplb_manager.update_placement(virtual_layer_id, routing_map)
        # Start asynchronous replica weight synchronization.
        self._eplb_weight_sync_event_handle = (
            self.eplb_manager.weight_sync(
                layer_id=virtual_layer_id, async_finish=True
            )
        )
        # Reroute from logical to physical expert space.
        # ultra_ep HIP kernel requires float32 probs (ultra_ep_hip.cpp:913).
        probs_fp32 = probs.float()
        probs_fp32, routing_map = self.eplb_manager.reroute(
            virtual_layer_id, probs_fp32, routing_map
        )
        probs = probs_fp32.to(probs.dtype)

        # HCU preprocess returns 2-tuple (no residual).
        # NOTE: weight_sync wait is deferred to AFTER preprocess.
        # dtoh_stream.wait_stream(main_stream) fires inside dispatch_preprocess;
        # if weight_sync wait is on main_stream at that point, dtoh also blocks
        # on weight_sync (~2ms × 384 calls = ~750ms extra). By waiting AFTER
        # preprocess, dtoh_stream only waits for the reroute kernel, not weight_sync.
        hidden_states, probs = self.preprocess(hidden_states, probs, routing_map)

        # Mark the autograd boundary before token dispatch.
        hidden_states = _EPLBReplicaGradReduceStartFunction.apply(
            hidden_states, self, virtual_layer_id
        )

        # dispatch 只读取 token、路由和概率，不读取 expert 权重。
        # 此时可以让它与 UltraEP 的异步 weight sync 并行。
        dispatched_input, probs = self.dispatch(hidden_states, probs)

        # 专家 GEMM 才会读取（可能刚同步完成的）副本权重。
        if self._eplb_weight_sync_event_handle is not None:
            wait_weight_sync = getattr(
                self.eplb_manager.runtime, "wait_weight_sync", None
            )
            if wait_weight_sync is None:
                self._eplb_weight_sync_event_handle.current_stream_wait()
            else:
                wait_weight_sync(
                    self._eplb_weight_sync_event_handle,
                    layer_id=virtual_layer_id,
                )
            self._eplb_weight_sync_event_handle = None

        output, mlp_bias = self.routed_experts_compute(dispatched_input, probs)
        # HCU combine has no shared_expert_output arg.
        output = self.combine(output)
        output = self.postprocess(output, shared_expert_output)

        if not self.moe_layer_recompute:
            output = _EPLBWeightSyncFunction.apply(
                output, self, virtual_layer_id
            )
        return output, mlp_bias

    if self.moe_layer_recompute:
        if (self.config.fp8 or self.config.fp4) and HAVE_TE:
            import megatron.core.parallel_state as ps
            outputs = te_checkpoint(
                custom_forward,
                False,
                tensor_parallel.random.get_cuda_rng_tracker,
                ps.get_tensor_model_parallel_group(),
                hidden_states,
            )
        else:
            outputs = tensor_parallel.checkpoint(
                custom_forward, False, hidden_states
            )
    else:
        outputs = custom_forward(hidden_states)

    return outputs
