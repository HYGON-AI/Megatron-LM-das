# Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from functools import partial
from typing import Optional

from megatron.core.models.backends import BackendSpecProvider
from megatron.core.models.gpt.moe_module_specs import _build_shared_experts
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_layer import MlpBuilder
from megatron.training import get_args

from hcu_megatron.core.transformer.moe.router import PrimusTopKRouter


def get_moe_module_spec_for_backend(
    backend: BackendSpecProvider,
    num_experts: Optional[int] = None,
    moe_grouped_gemm: Optional[bool] = False,
    use_te_activation_func: bool = False,
) -> MlpBuilder:
    """Helper function to get module spec for MoE"""
    assert num_experts is not None

    linear_fc1 = backend.column_parallel_linear()
    linear_fc2 = backend.row_parallel_linear()
    activation_func = backend.activation_func()

    mlp = MLPSubmodules(
        linear_fc1=linear_fc1, linear_fc2=linear_fc2, activation_func=activation_func
    )

    experts = backend.grouped_mlp_modules(moe_grouped_gemm is not None and moe_grouped_gemm)
    # shared experts spec
    shared_experts = partial(_build_shared_experts, submodules=mlp)

    # use PrimusTopKRouter if use_turbo_topk_router is True
    router = PrimusTopKRouter if get_args().use_turbo_topk_router else TopKRouter

    # MoE module spec
    return partial(
        MoELayer, submodules=MoESubmodules(experts=experts, shared_experts=shared_experts, router=router)
    )
