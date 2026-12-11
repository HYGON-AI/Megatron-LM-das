# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from typing import Callable

from megatron.core.enums import ModelType
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule

from hcu_megatron.training import get_args


def build_virtual_pipeline_stages(
    build_model_func: Callable,
    pg_collection: ProcessGroupCollection,
    vp_size: int | None,
    model_type: ModelType = ModelType.encoder_or_decoder,
) -> list[MegatronModule]:
    """Build virtual pipeline stages if using virtual pipeline parallelism.

    Args:
        build_model_func: Function from ``ModelBuilder`` that builds a single stage of the model.
        pg_collection: Model communication process groups.
        vp_size: Virtual pipeline parallel size. If ``None`` or PP size is 1, a single stage is built.
        model_type: Deprecated flag, only used for backwards compatibility.

    Returns:
        List of model stages. Contains one entry per VP rank, or a single entry if VP is not enabled.
    """
    from megatron.core.pipeline_parallel.utils import (
        is_pp_first_stage,
        is_pp_last_stage,
        is_vp_first_stage,
        is_vp_last_stage,
    )

    args = get_args()
    pp_group = pg_collection.pp
    if pp_group.size() > 1 and vp_size is not None:
        # Create multiple model stages for virtual pipeline
        model_list = []
        for i in range(vp_size):
            pre_process = is_vp_first_stage(vp_stage=i, vp_size=vp_size) and is_pp_first_stage(pp_group)
            post_process = is_vp_last_stage(vp_stage=i, vp_size=vp_size) and is_pp_last_stage(pp_group)
            model = build_model_func(
                pg_collection,
                pre_process=pre_process,
                post_process=post_process,
                vp_stage=i,
            )
            model.model_type = model_type
            model_list.append(model)

    elif args.schedule_method == "dualpipev":
        model_list = []

        args.dualpipev_first_chunk = True

        first_model = build_model_func(
            pg_collection,
            pre_process=is_pp_first_stage(pp_group),
            post_process=False,
            vp_stage=0,
        )
        first_model.model_type = model_type
        model_list.append(first_model)

        args.dualpipev_first_chunk = False
        second_model = build_model_func(
            pg_collection,
            pre_process=False,
            post_process=is_pp_first_stage(pp_group),
            vp_stage=1,
        )
        second_model.model_type = model_type
        model_list.append(second_model)
    
    else:
        # Single stage, no VP
        pre_process = is_pp_first_stage(pp_group)
        post_process = is_pp_last_stage(pp_group)
        model = build_model_func(pg_collection, pre_process=pre_process, post_process=post_process)
        model.model_type = model_type
        model_list = [model]

    return model_list
