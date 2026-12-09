# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
import argparse
import logging
import sys
import warnings
from dataclasses import field, make_dataclass, MISSING
from functools import wraps

import torch
import torch.nn.functional as F

from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.transformer.cuda_graph_config import (
    ALLOWED_INFERENCE_SCOPES,
    get_deprecated_cuda_graph_modules_migration,
    normalize_cuda_graph_modules,
    normalize_inference_cuda_graph_scope,
    validate_deprecated_cuda_graph_modules_migration_inputs,
)
from megatron.core.transformer.enums import (
    AttnBackend,
    CudaGraphModule,
    CudaGraphScope,
)
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout
from megatron.core.transformer.transformer_config import TransformerConfig as MegatronCoreTransformerConfig
from megatron.core.transformer.transformer_config import MLATransformerConfig as MegatronCoreMLATransformerConfig
from megatron.core.utils import (
    _validate_dsa_kernel_backend_dependencies,
    get_te_version,
    init_method_normal,
    is_te_min_version,
    is_torch_min_version,
    mup_scaled_init_method_normal,
    scaled_init_method_normal,
)
from megatron.core._rank_utils import log_single_rank

from hcu_megatron.training.arguments import add_adaptor_args, get_adaptor_args

logger = logging.getLogger(__name__)

try:
    from packaging.version import Version as PkgVersion

    HAVE_PACKAGING = True
except ImportError:
    HAVE_PACKAGING = False

# 动态生成的 config 子类缓存, 以其基类为 key。
# 同一种 config 只生成一次, 避免每个实例都造一个一次性的类。
_DYNAMIC_CONFIG_CLASSES = {}


def _rebuild_dynamic_config(base_cls, field_names, state):
    """unpickle 时在接收端重建动态 config 实例。

    接收端按需重新生成(或复用缓存的)动态子类, 再把属性状态灌回去, 因此不要求
    接收端事先创建过同名的动态类。base_cls 是真实模块里可导入的类, 本身能正常
    pickle。
    """
    fields = [(name, object, field(init=False)) for name in field_names]
    cls = _make_picklable_dataclass(base_cls, fields)
    obj = cls.__new__(cls)
    obj.__dict__.update(state)
    return obj


def _dynamic_config_reduce(self):
    """让动态 config 以"基类 + 字段名 + 状态"的形式序列化。

    默认的 pickle 协议只记录"模块名 + 类名", 依赖接收端存在同名类; 各 rank 的
    模型结构不同, 该假设不成立(见 _make_picklable_dataclass 的说明)。
    """
    cls = type(self)
    return (
        _rebuild_dynamic_config,
        (cls.__dynamic_base__, cls.__dynamic_fields__, self.__dict__),
    )


def _make_picklable_dataclass(base_cls, fields):
    """生成 base_cls 的动态子类, 并保证它可以被 pickle。

    直接用 make_dataclass() 造出来的类无法被 pickle: pickle 序列化实例时只记录
    "模块名 + 类名", 反序列化时靠 getattr(模块, 类名) 找回类定义。而动态类
    (1) 从未被赋值到任何模块上, (2) 不传 module= 时 __module__ 取自调用方栈帧,
    经由 ABCMeta 的 model provider 调用时会落到 'abc'。于是报错:
        Can't pickle <class 'abc.GPTModelProvider'>

    这会影响 Megatron-Bridge 导出 HF 格式权重: 它在导出 QKV 时需要跨流水线并行
    (PP) 广播模型 config, 而 broadcast_object_list() 内部使用 pickle。PP=1 时
    不发生广播, 所以只在 PP>1 时暴露。

    仅把类注册到模块上还不够: 各 rank 持有的子模块不同, 动态类的创建顺序和数量
    也不同, 若用创建序号命名, 同一个名字在不同 rank 上会指向不同的类, 甚至在
    接收端根本不存在, 于是 unpickle 报:
        Can't get attribute '_Dynamic_Qwen3VLTransformerConfig_2'

    因此这里做两件事:
      1) 用基类的模块名+类名生成确定性名字, 与创建顺序无关, 各 rank 一致;
      2) 通过 __reduce__ 让实例以"基类 + 字段名 + 状态"序列化, 接收端按需重建,
         不要求接收端预先存在该动态类。
    动态类仍是 base_cls 的子类, isinstance 判断不受影响。
    """
    cached = _DYNAMIC_CONFIG_CLASSES.get(base_cls)
    if cached is not None:
        return cached

    cls = make_dataclass(base_cls.__name__, fields=fields, bases=(base_cls,))

    holder = sys.modules[__name__]
    # same base class yields the same name regardless of rank
    unique_name = "_Dynamic_{}_{}".format(
        base_cls.__module__.replace(".", "_"), base_cls.__name__
    )
    cls.__module__ = holder.__name__
    cls.__qualname__ = unique_name
    cls.__name__ = unique_name
    # Referenced by _dynamic_config_reduce when restoring the instance from a pickled state
    cls.__dynamic_base__ = base_cls
    cls.__dynamic_fields__ = tuple(f[0] for f in fields)
    cls.__reduce__ = _dynamic_config_reduce
    setattr(holder, unique_name, cls)

    _DYNAMIC_CONFIG_CLASSES[base_cls] = cls
    return cls


class TransformerConfig:
    def __post_init__(self):
        """Python dataclass method that is used to modify attributes after initialization.
        See https://docs.python.org/3/library/dataclasses.html#post-init-processing for more
        details.
        """
        adaptor_field_specs = {name: spec for name, spec in field_specs_from_parser().items() if not hasattr(self, name)}

        # construct a dataclass with new fields
        new_fields = []
        for name, (typ, default) in adaptor_field_specs.items():
            if isinstance(default, type(field())):
                new_fields.append((name, typ, default))
            else:
                new_fields.append((name, typ, field(default=default)))
        self.__class__ = _make_picklable_dataclass(self.__class__, new_fields)

        try:
            adaptor_args = get_adaptor_args()
        except AssertionError:
            adaptor_args = None

        # set value for extra attrs
        for name, (typ, default) in adaptor_field_specs.items():
            if adaptor_args is not None:
                setattr(self, name, getattr(adaptor_args, name))
            elif isinstance(default, type(field())):
                factory = default.default_factory
                setattr(self, name, factory() if factory is not MISSING else default.default)
            else:
                setattr(self, name, default)

        super(MegatronCoreTransformerConfig, self).__post_init__()

        # When fp32 residual connections are enabled, pipeline parallel communication must
        # use fp32 to match the dtype of the residual stream between pipeline stages.
        if self.fp32_residual_connection and self.pipeline_dtype is not None:
            if self.pipeline_dtype != torch.float:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"fp32_residual_connection is enabled, overriding pipeline_dtype "
                    f"from {self.pipeline_dtype} to torch.float to match the "
                    f"residual stream dtype between pipeline stages.",
                )
            self.pipeline_dtype = torch.float

        if self.fp16 and self.bf16:
            raise ValueError(
                f"Only one of self.fp16: {self.fp16} and self.bf16 {self.bf16} should be True."
            )

        # Apply BF16 matmul precision setting if needed
        if self.bf16 and self.disable_bf16_reduced_precision_matmul:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        if self.num_attention_heads % self.tensor_model_parallel_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = 4 * self.hidden_size

        if self.kv_channels is None:
            self.kv_channels = self.hidden_size // self.num_attention_heads

        if self.num_query_groups is None:
            self.num_query_groups = self.num_attention_heads

        if (
            self.num_query_groups % self.tensor_model_parallel_size != 0
            and self.tensor_model_parallel_size % self.num_query_groups != 0
        ):
            raise ValueError(
                f"num_query_groups ({self.num_query_groups}) must be a multiple or divisor of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.experimental_attention_variant == "gated_delta_net":
            assert (
                self.linear_attention_freq is not None
            ), f"linear_attention_freq must be set for linear gated_delta_net."

            # Check required parameters
            assert (
                self.linear_conv_kernel_dim is not None
            ), "linear_conv_kernel_dim must be set for gated delta net."
            assert (
                self.linear_key_head_dim is not None
            ), "linear_key_head_dim must be set for gated delta net."
            assert (
                self.linear_value_head_dim is not None
            ), "linear_value_head_dim must be set for gated delta net."
            assert (
                self.linear_num_key_heads is not None
            ), "linear_num_key_heads must be set for gated delta net."
            assert (
                self.linear_num_value_heads is not None
            ), "linear_num_value_heads must be set for gated delta net."
            assert self.linear_num_value_heads % self.linear_num_key_heads == 0, (
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be a multiple of "
                f"linear_num_key_heads ({self.linear_num_key_heads})."
            )

            # Check tensor parallelism compatibility
            tp_cp_size = self.tensor_model_parallel_size * self.context_parallel_size
            assert self.linear_num_key_heads % tp_cp_size == 0, (
                f"{self.linear_num_key_heads=} must be a multiple of "
                f"({self.tensor_model_parallel_size=} * {self.context_parallel_size=})."
            )
            assert self.linear_num_value_heads % tp_cp_size == 0, (
                f"{self.linear_num_value_heads=} must be a multiple of "
                f"({self.tensor_model_parallel_size=} * {self.context_parallel_size=})."
            )
        elif self.experimental_attention_variant == "dsa":
            _validate_dsa_kernel_backend_dependencies(self.dsa_kernel_backend)
            if self.add_bias_linear:
                raise ValueError(
                    "DSA uses AbsorbedMLASelfAttention, which requires add_bias_linear=False. "
                    "Disable linear bias for DSA configs."
                )
            if self.dsa_indexer_topk_freq < 1:
                raise ValueError(
                    f"dsa_indexer_topk_freq must be positive, got {self.dsa_indexer_topk_freq}."
                )
            if self.dsa_indexer_skip_topk_offset < 0:
                raise ValueError(
                    "dsa_indexer_skip_topk_offset must be non-negative, got "
                    f"{self.dsa_indexer_skip_topk_offset}."
                )

        if self.fp8:
            # cannot support first last layer bf16 with delayed scaling
            if self.first_last_layers_bf16 and self.fp8_recipe == Fp8Recipe.delayed:
                raise ValueError("Delayed scaling does not support first / last layer in BF16.")

            # max bf16 layers per pipeline stage
            max_bf16_layers_per_pipeline_stage = (
                self.num_layers // self.pipeline_model_parallel_size
            )

            # check start/end bf16 layer counts are valid
            if self.first_last_layers_bf16:
                if (
                    self.num_layers_at_start_in_bf16 < 0
                    or self.num_layers_at_start_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_start_in_bf16 ({self.num_layers_at_start_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )
                if (
                    self.num_layers_at_end_in_bf16 < 0
                    or self.num_layers_at_end_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_end_in_bf16 ({self.num_layers_at_end_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )

            if self.fp8_recipe == Fp8Recipe.custom:
                if not self.fp8_quantizer_factory:
                    raise ValueError(
                        "fp8_quantizer_factory must be provided when fp8_recipe is 'custom'. "
                        "Specify a Python import path (e.g., package.module.quantizer_factory) "
                        "via --fp8-quantizer-factory."
                    )

        if self.fp8_param and not self.fp8:
            raise ValueError("fp8_param must be used together with fp8 mode.")

        if self.fp8_output_proj:
            if not self.fp8:
                raise ValueError("fp8_output_proj must be used together with fp8 mode.")
            if self.fp8_recipe != Fp8Recipe.mxfp8:
                raise ValueError(
                    f"fp8_output_proj requires fp8_recipe='mxfp8', got " f"'{self.fp8_recipe}'."
                )

        # FP4 validation
        if self.fp4_param and not self.fp4:
            raise ValueError("fp4_param must be used together with fp4 mode.")

        if self.fp4 and self.fp8:
            raise ValueError("fp4 and fp8 cannot be used simultaneously. Please choose one.")

        if self.fp4 and self.fp4_recipe == Fp4Recipe.custom:
            if not self.fp4_quantizer_factory:
                raise ValueError(
                    "fp4_quantizer_factory must be provided when fp4_recipe is 'custom'. "
                    "Specify a Python import path (e.g., package.module.quantizer_factory) "
                    "via --fp4-quantizer-factory."
                )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        if self.expert_model_parallel_size > 1 and self.num_moe_experts is None:
            raise ValueError("num_moe_experts must be non None to use expert-parallel.")

        if self.transformer_impl == "inference_optimized" and self.num_moe_experts is not None:
            if self.expert_tensor_parallel_size > 1:
                raise ValueError(
                    "Inference-optimized MoE layers does not support expert tensor parallelism."
                )
            if self.moe_expert_capacity_factor is not None:
                raise ValueError("Inference-optimized MoE layers only support dropless MoE ")
            if self.moe_router_padding_for_quantization:
                raise ValueError(
                    "Inference-optimized MoE layers do not support padded "
                    "routing map for quantization."
                )
            if self.moe_router_dtype != "fp32":
                raise ValueError(
                    "--transformer-impl='inference_optimized' requires --moe-router-dtype=fp32 "
                    "to avoid costly dtype conversions during decode."
                )

            if self.gated_linear_unit:
                raise ValueError(
                    "--transformer-impl='inference_optimized' does not yet support "
                    "gated linear units (SwiGLU/GeGLU)."
                )

            if self.fp8 == "mxfp8":
                if not self.fp8_param:
                    raise ValueError(
                        "fp8_param must be enabled when using "
                        "--transformer-impl='inference_optimized' with --fp8-recipe='mxfp8'. "
                        "Please set --fp8-param-gather."
                    )

            try:
                self.inference_grouped_gemm_backend = InferenceGroupedGemmBackend(
                    self.inference_grouped_gemm_backend
                )
            except ValueError:
                raise ValueError(
                    f"inference_grouped_gemm_backend must be 'flashinfer', 'torch', or 'vllm', "
                    f"got '{self.inference_grouped_gemm_backend}'"
                )

            if (
                self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
                and self.fp8 == "mxfp8"
            ):
                raise ValueError(
                    "FlashInfer is not compatible with MXFP8 quantization. "
                    "Set inference_grouped_gemm_backend to 'torch'."
                )

            if (
                self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.VLLM
                and self.fp8 == "mxfp8"
            ):
                raise ValueError(
                    "vLLM Triton fused MoE only supports BF16. "
                    "Set inference_grouped_gemm_backend to 'torch' for MXFP8."
                )

        if self.num_moe_experts is not None and self.num_moe_experts <= 0:
            raise ValueError("num_moe_experts must be non-negative.")

        if self.num_moe_experts is not None and self.moe_ffn_hidden_size is None:
            self.moe_ffn_hidden_size = self.ffn_hidden_size
            warnings.warn("moe_ffn_hidden_size is not set, using ffn_hidden_size instead.")

        if self.num_moe_experts is None and self.moe_ffn_hidden_size is not None:
            is_mixed_model = (
                isinstance(self.moe_layer_freq, list) and 0 in self.moe_layer_freq
            ) or (isinstance(self.moe_layer_freq, int) and self.moe_layer_freq > 1)
            if is_mixed_model:
                warnings.warn(
                    "moe_ffn_hidden_size is set but num_moe_experts is None. "
                    "This is expected for dense layers in a mixed dense/MoE model "
                    "(moe_layer_freq indicates some layers remain dense). "
                    "moe_ffn_hidden_size will be ignored for this layer."
                )
                self.moe_ffn_hidden_size = None
            else:
                raise ValueError(
                    "moe_ffn_hidden_size is set but num_moe_experts is None. "
                    "Please set num_moe_experts or remove moe_ffn_hidden_size."
                )

        if self.moe_single_grouped_weight or self.moe_single_grouped_bias:
            if not self.moe_grouped_gemm:
                raise ValueError(
                    "moe_single_grouped_weight and moe_single_grouped_bias require "
                    "moe_grouped_gemm=True."
                )
            if not is_te_min_version("2.14.0"):
                raise ValueError(
                    "moe_single_grouped_weight and moe_single_grouped_bias require "
                    f"transformer-engine>=2.14.0, but your version is {get_te_version()}."
                )
        if self.moe_single_grouped_weight:
            # Single grouped weights are supported for high-precision primary weights
            # (BF16/FP16), MXFP8 primary weights, and NVFP4 primary weights.
            # Other quantized primary-weight paths need grouped partial-cast support
            # before they are safe to enable.
            if (self.fp8 and self.fp8_recipe != Fp8Recipe.mxfp8) or (
                self.fp4 and self.fp4_recipe != Fp4Recipe.nvfp4
            ):
                raise ValueError(
                    "moe_single_grouped_weight is currently supported with high-precision "
                    "primary weights, fp8_recipe='mxfp8', or fp4_recipe='nvfp4'."
                )
            if not self.use_transformer_engine_op_fuser:
                raise ValueError(
                    "moe_single_grouped_weight requires "
                    "use_transformer_engine_op_fuser=True. The non-op-fuser TE GroupedLinear "
                    "path splits the grouped parameter into per-expert tensors and does not "
                    "support single-grouped-weight training."
                )
        if self.moe_single_grouped_bias and not self.add_bias_linear:
            raise ValueError("moe_single_grouped_bias requires add_bias_linear=True.")

        if self.moe_enable_deepep:
            if self.moe_token_dispatcher_type != "flex":
                raise ValueError("DeepEP backend is only supported with flex token dispatcher.")
            if self.moe_flex_dispatcher_backend == "hybridep":
                raise ValueError("Only one backend is supported for flex token dispatcher.")
            self.moe_flex_dispatcher_backend = "deepep"
            warnings.warn(
                "moe_enable_deepep is deprecated."
                "Please use --moe-flex-dispatcher-backend=deepep instead."
            )

        if self.moe_token_dispatcher_type == "flex":
            if self.moe_pad_expert_input_to_capacity and (
                self.moe_enable_deepep or self.moe_flex_dispatcher_backend == "deepep"
            ):
                raise ValueError(
                    "Flex token dispatcher with deepep backend does not support "
                    "moe_pad_expert_input_to_capacity"
                )

        if self.moe_flex_dispatcher_backend == "ncclep":
            if self.moe_token_dispatcher_type != "flex":
                raise ValueError(
                    "moe_flex_dispatcher_backend='ncclep' requires "
                    "moe_token_dispatcher_type='flex'."
                )

        # moe_deepep_num_sms / moe_hybridep_num_sms are deprecated and unified into
        # moe_flex_dispatcher_num_sms. If either is set, route it (an explicit
        # moe_flex_dispatcher_num_sms takes precedence) and warn.
        _deprecated_num_sms = {
            name: getattr(self, name)
            for name in ("moe_deepep_num_sms", "moe_hybridep_num_sms")
            if getattr(self, name) is not None
        }
        if _deprecated_num_sms:
            warnings.warn(
                f"{', '.join(_deprecated_num_sms)} is deprecated. "
                "Use moe_flex_dispatcher_num_sms instead."
            )
            if self.moe_flex_dispatcher_num_sms is None:
                if len(set(_deprecated_num_sms.values())) > 1:
                    raise ValueError(
                        f"Conflicting deprecated SM-count knobs {_deprecated_num_sms}; set a "
                        "single moe_flex_dispatcher_num_sms instead."
                    )
                self.moe_flex_dispatcher_num_sms = next(iter(_deprecated_num_sms.values()))

        if self.moe_shared_expert_intermediate_size is not None:
            if self.moe_shared_expert_intermediate_size <= 0:
                raise ValueError(
                    f"moe_shared_expert_intermediate_size must be "
                    f"num_shared_experts * ffn_size_of_each_shared_expert, "
                    f"but got {self.moe_shared_expert_intermediate_size}"
                )
            if self.moe_shared_expert_overlap and self.moe_token_dispatcher_type not in [
                "alltoall",
                "flex",
            ]:
                raise ValueError(
                    f"moe_shared_expert_overlap only works with alltoall or flex token dispatcher."
                )

        if isinstance(self.moe_router_load_balancing_type, list):
            assert isinstance(self.moe_aux_loss_coeff, list) and len(
                self.moe_aux_loss_coeff
            ) == len(self.moe_router_load_balancing_type), (
                "moe_aux_loss_coeff must be a list of the same length as "
                "moe_router_load_balancing_type"
            )

        if self.moe_expert_capacity_factor is not None:
            if self.moe_expert_capacity_factor < 0:
                self.moe_expert_capacity_factor = None
            if isinstance(self.moe_router_load_balancing_type, list):
                for load_balancing_type in self.moe_router_load_balancing_type:
                    if load_balancing_type not in [
                        "aux_loss",
                        "seq_aux_loss",
                        "global_aux_loss",
                        "none",
                    ]:
                        raise ValueError(
                            "moe_expert_capacity_factor only works with aux_loss, "
                            "seq_aux_loss, global_aux_loss or none load balancing"
                        )
            elif self.moe_router_load_balancing_type not in [
                "aux_loss",
                "seq_aux_loss",
                "global_aux_loss",
                "none",
            ]:
                raise ValueError(
                    "moe_expert_capacity_factor only works with aux_loss, "
                    "seq_aux_loss, global_aux_loss or none load balancing"
                )

        if self.moe_pad_expert_input_to_capacity:
            if self.moe_expert_capacity_factor is None:
                raise ValueError(
                    "moe_expert_capacity_factor must be set to use moe_pad_expert_input_to_capacity"
                )

        if self.moe_expert_rank_capacity_factor is not None:
            if self.moe_flex_dispatcher_backend not in ("hybridep", "ncclep"):
                raise ValueError(
                    "moe_expert_rank_capacity_factor requires moe_flex_dispatcher_backend to be "
                    "'hybridep' or 'ncclep'."
                )
            if (
                self.moe_flex_dispatcher_backend == "hybridep"
                and not self.use_transformer_engine_op_fuser
            ):
                raise ValueError(
                    "moe_expert_rank_capacity_factor with the 'hybridep' backend requires "
                    "use_transformer_engine_op_fuser to be enabled."
                )

        if self.cpu_offloading and (
            self.cpu_offloading_num_layers < 0 or self.cpu_offloading_num_layers >= self.num_layers
        ):
            raise ValueError(
                f"CPU offloading can be done only for layers less than {self.num_layers}"
            )

        if self.cpu_offloading and self.pipeline_model_parallel_size > 1:
            raise ValueError(
                "Currently there is no support for Pipeline parallelism with CPU offloading"
            )

        if self.cpu_offloading and self.recompute_granularity is not None:
            raise ValueError(
                "CPU offloading does not work when activation recomputation is enabled"
            )

        # Recompute specific transformer layers to save activation memory without enabling full recomputation
        # https://rocm.blogs.amd.com/software-tools-optimization/primus-moe-package/README.html#feature-6-recompute-selected-layers
        if self.recompute_layer_ids is not None:
            assert isinstance(
                self.recompute_layer_ids, list
            ), f"recompute_layer_ids={self.recompute_layer_ids} should be a list"
            recompute_layer_ids = list(set(self.recompute_layer_ids))
            assert len(recompute_layer_ids) > 0, "recompute layer ids is null"
            for layer_id in recompute_layer_ids:
                assert (
                    layer_id >= 0 and layer_id < self.num_layers
                ), f"recompute layer id must be between 0 and {self.num_layers - 1}"

        if self.recompute_mtp_layer_ids is not None:
            assert isinstance(
                self.recompute_mtp_layer_ids, list
            ), f"recompute_mtp_layer_ids={self.recompute_mtp_layer_ids} should be a list"
            recompute_mtp_layer_ids = list(set(self.recompute_mtp_layer_ids))
            assert len(recompute_mtp_layer_ids) > 0, "recompute layer ids is null"
            for layer_id in recompute_mtp_layer_ids:
                assert (
                    layer_id >= 0 and layer_id < self.mtp_num_layers
                ), f"recompute layer id must be between 0 and {self.mtp_num_layers - 1}"

        if (
            self.recompute_layer_ids is not None
            or self.recompute_mtp_layer_ids is not None
        ):
            if self.recompute_granularity != "full":
                raise ValueError(
                    f'When using recompute_layer_ids or recompute_mtp_layer_ids, recompute_granuarlity: {self.recompute_granularity} must be "full"'
                )

            if self.recompute_method is not None:
                raise ValueError(
                    f"When using recompute_layer_ids or recompute_mtp_layer_ids, recompute_method: {self.recompute_method} must be None."
                )

        # Validation for "mhc" in recompute_modules
        if self.recompute_granularity == "selective" and "mhc" in self.recompute_modules:
            if not self.enable_hyper_connections:
                raise ValueError(
                    "'mhc' in recompute_modules requires enable_hyper_connections=True."
                )
            if "mlp" in self.recompute_modules:
                raise ValueError(
                    "'mhc' and 'mlp' in recompute_modules cannot be used together. "
                    "They use different checkpoint mechanisms that may conflict."
                )
            if self.mhc_recompute_layer_num is not None and (
                isinstance(self.mhc_recompute_layer_num, bool)
                or not isinstance(self.mhc_recompute_layer_num, int)
                or self.mhc_recompute_layer_num < 1
            ):
                raise ValueError(
                    "mhc_recompute_layer_num must be a positive integer when "
                    "'mhc' is in recompute_modules."
                )
            if self.fine_grained_activation_offloading:
                raise ValueError(
                    "'mhc' in recompute_modules is incompatible with "
                    "fine_grained_activation_offloading. The mHC recompute hook fires "
                    "before the offloading backward chunk is initialized, causing "
                    "tensor_pop on a None chunk. Disable one of them."
                )

        if (
            self.enable_hyper_connections
            and self.recompute_granularity == "selective"
            and "mhc" not in self.recompute_modules
        ):
            warnings.warn(
                "HyperConnections are enabled but 'mhc' is not in "
                "recompute_modules with selective recompute. Consider adding 'mhc' to "
                "recompute_modules with selective recompute to reduce activation memory."
            )

        # Validation for hyper_connections with MTP
        if self.enable_hyper_connections and self.mtp_num_layers is not None:
            raise ValueError(
                "enable_hyper_connections is not compatible with Multi-Token Prediction (MTP). "
                "Please disable MTP (set mtp_num_layers=None) when using hyper connections."
            )

        if self.recompute_granularity == 'selective':
            if len(self.recompute_modules) > 0:
                modules_set = set(self.recompute_modules)
                if 'experts' in modules_set or 'router' in modules_set:
                    assert 'moe' not in modules_set, (
                        "'moe' cannot be used together with 'experts' or 'router' in recompute_modules. "
                        "Please choose either 'moe' or a combination of 'experts' and/or 'router'."
                    )

        if self.recompute_granularity is not None:
            if self.recompute_granularity not in ["full", "selective"]:
                raise ValueError(
                    f'When using recompute_granuarlity: {self.recompute_granularity} must be "full"'
                    'or "selective".'
                )

            if self.recompute_method is not None:
                if self.recompute_method not in ["block", "uniform"]:
                    raise ValueError(
                        f'recompute_method: {self.recompute_method} must be "block" or "uniform".'
                    )
            elif self.recompute_granularity != "selective":
                if self.recompute_layer_ids is None and self.recompute_mtp_layer_ids is None:
                    raise ValueError(
                        f"Using recompute_granularity: {self.recompute_granularity} so "
                        'recompute_method must be "block" or "uniform"'
                    )

            if self.recompute_granularity != "selective" and self.recompute_num_layers is None:
                if self.recompute_layer_ids is None and self.recompute_mtp_layer_ids is None:
                    raise ValueError(
                        f"When using recompute_granularity: {self.recompute_granularity} "
                        "recompute_num_layers must be between "
                        "1 and num_layers_per_pipeline_rank: "
                        f"{self.num_layers // self.pipeline_model_parallel_size}"
                    )
            elif (
                self.recompute_granularity == "selective" and self.recompute_num_layers is not None
            ):
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be None."
                )

            if self.distribute_saved_activations and self.sequence_parallel:
                raise ValueError(
                    f"distribute_saved_activations: {self.distribute_saved_activations} must be "
                    f"false when sequence parallel is enabled: {self.sequence_parallel}"
                )

        if self.recompute_modules is None:
            self.recompute_modules = ["core_attn"]

        if self.recompute_granularity == "selective":
            if len(self.recompute_modules) > 0:
                allowed_modules = {
                    "core_attn",
                    "moe_act",
                    "layernorm",
                    "mla_up_proj",
                    "mlp",
                    "moe",
                    "shared_experts",
                    "gdn_norm_out",
                    "experts",
                    "router",
                    "mhc",
                }
                invalid_modules = set(self.recompute_modules) - allowed_modules
                assert not invalid_modules, (
                    f"Invalid choices for recompute_modules: {invalid_modules}. "
                    f"Allowed modules are: {allowed_modules}"
                )

            if "moe_act" in self.recompute_modules and not self.moe_grouped_gemm:
                raise ValueError(
                    "moe_act in recompute_modules is only supported with moe_grouped_gemm."
                )

            if "mla_up_proj" in self.recompute_modules and not self.multi_latent_attention:
                raise ValueError(
                    "mla_up_proj in recompute_modules is only supported with "
                    "multi_latent_attention."
                )

            if (
                "gdn_norm_out" in self.recompute_modules
                and self.experimental_attention_variant != "gated_delta_net"
            ):
                raise ValueError(
                    "gdn_norm_out in recompute_modules is only supported with "
                    "experimental_attention_variant='gated_delta_net'."
                )

            if "core_attn" in self.recompute_modules:
                warnings.warn(
                    "If you are using transformer_engine as the transformer implementation, "
                    "the core_attn is from transformer_engine and may be the fused version. "
                    "For fused attention, you have no need to set 'core_attn' to recompute. "
                    "Please check that the core_attn recompute is really needed."
                )

            if "shared_experts" in self.recompute_modules:
                if (
                    self.moe_shared_expert_intermediate_size is not None
                    and self.moe_shared_expert_overlap
                ):
                    raise ValueError(
                        "shared_experts recompute cannot work with --moe-shared-expert-overlap."
                    )

            if self.fp8:
                if "moe_act" in self.recompute_modules or "layernorm" in self.recompute_modules:
                    if self.fp8_recipe == 'delayed':
                        raise ValueError(
                            "Delayed scaling does not support moe_act and layernorm recompute "
                            "for fp8."
                        )
                    if not is_te_min_version("2.6.0dev0"):
                        raise ValueError(
                            "moe_act and layernorm recompute for fp8 needs "
                            "transformer-engine>=2.6.0dev0, "
                            f"but your version is {get_te_version()}."
                        )

        if self.moe_layer_recompute:
            warnings.warn(
                "--moe-layer-recompute is deprecated. "
                "Use --recompute-granularity selective --recompute-modules moe_layer instead."
            )
            if self.recompute_granularity == "full":
                raise ValueError(
                    "Do not set --moe-layer-recompute with full recompute granularity. "
                )
            self.recompute_granularity = "selective"
            if "moe" not in self.recompute_modules:
                self.recompute_modules.append("moe")

        if self.fine_grained_activation_offloading:
            assert (
                not self.cpu_offloading
            ), "fine_grained_activation_offloading cannot be enabled with cpu_offloading."
            assert self.offload_modules is not None and len(self.offload_modules) > 0
            allowed_modules = {
                "core_attn",
                "attn_proj",
                "expert_fc1",
                "fused_group_mlp",
                "moe_act",
                "attn_norm",
                "mlp_norm",
                "qkv_linear",
            }
            invalid_modules = set(self.offload_modules) - allowed_modules
            assert not invalid_modules, (
                f'Invalid choices for offload_modules: {invalid_modules}. '
                f'Allowed modules are: {allowed_modules}'
            )
            if "attn_proj" in self.offload_modules and "core_attn" not in self.offload_modules:
                raise ValueError(
                    "attn_proj cannot be set to offload_modules alone without core_attn "
                    "because the input of attn_proj is the output of core_attn, "
                    "which is needed in core_attn.backward()."
                )
            if self.recompute_granularity == "selective" and "moe" in self.recompute_modules:
                offload_inside_moe = {"moe_act", "expert_fc1", "fused_group_mlp"} & set(
                    self.offload_modules
                )
                assert not offload_inside_moe, (
                    f"Cannot offload {offload_inside_moe} while recomputing the entire MoE layer. "
                    f"'moe' in recompute_modules wraps the full MoE forward in a checkpoint, "
                    f"so offloading activations inside it is redundant and will cause errors. "
                    f"Either remove 'moe' from --recompute-modules or remove "
                    f"{offload_inside_moe} from --offload-modules."
                )
            assert (
                self.min_offloaded_tensor_size >= 0
            ), "min_offloaded_tensor_size must be non-negative."
            assert (
                self.activation_offload_fraction >= 0 and self.activation_offload_fraction <= 1
            ), "activation_offload_fraction must be in range [0, 1]."
            assert (
                self.delta_offload_bytes_across_pp_ranks >= 0
            ), "delta_offload_bytes_across_pp_ranks must be non-negative."

            if "fused_group_mlp" in self.offload_modules:
                if not self.use_transformer_engine_op_fuser:
                    raise ValueError("fused_group_mlp requires use_transformer_engine_op_fuser.")
                moe_partial_offload = {"expert_fc1", "moe_act"} & set(self.offload_modules)
                if moe_partial_offload:
                    raise ValueError(
                        "fused_group_mlp offloads the whole fused grouped MLP and cannot be "
                        f"combined with expert_fc1 or moe_act. Remove: {moe_partial_offload}"
                    )
        if self.moe_paged_stash:
            if self.cpu_offloading:
                raise ValueError("moe_paged_stash cannot be enabled with cpu_offloading.")
            if self.moe_expert_rank_capacity_factor is None:
                raise ValueError(
                    "moe_paged_stash requires moe_expert_rank_capacity_factor to be set; "
                    "there is no need to use paged stashing without it."
                )
            moe_offload_conflict = {"expert_fc1", "moe_act", "fused_group_mlp"} & set(
                self.offload_modules
            )
            if moe_offload_conflict:
                raise ValueError(
                    "When moe_paged_stash is enabled, offload_modules must not include "
                    f"expert_fc1, moe_act, or fused_group_mlp "
                    f"(paged stash covers those activations). "
                    f"Remove: {moe_offload_conflict}"
                )

        if (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ) and (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            raise ValueError(
                "num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage cannot be"
                "set at the same time with account_for_embedding_in_pipeline_split"
                "and account_for_loss_in_pipeline_split"
            )

        # PP layout
        if self.pipeline_model_parallel_layout is not None:
            # If pipeline layout is set, we will check the conflicts
            # with other pipeline layout arguments.
            any_conflict = (
                self.num_layers_in_first_pipeline_stage is not None
                or self.num_layers_in_last_pipeline_stage is not None
                or self.account_for_embedding_in_pipeline_split
                or self.account_for_loss_in_pipeline_split
            )
            if any_conflict:
                raise ValueError(
                    "pipeline_model_parallel_layout cannot be set"
                    " with other pipeline layout arguments."
                    f" {self.num_layers_in_first_pipeline_stage=},"
                    f" {self.num_layers_in_last_pipeline_stage=},"
                    f" {self.account_for_embedding_in_pipeline_split=},"
                    f" {self.account_for_loss_in_pipeline_split=}."
                )

            # Transfer pipeline_model_parallel_layout from str or list to
            # PipelineParallelLayerLayout
            if isinstance(self.pipeline_model_parallel_layout, str):
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout.from_str(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )
            elif isinstance(self.pipeline_model_parallel_layout, list):
                # Since list is not hashable, the initialization will not be cached.
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )

            # Check whether the input VPP size conflicts with the PP layout
            detected_vpp_size = (
                self.pipeline_model_parallel_layout.virtual_pipeline_model_parallel_size
            )
            if self.virtual_pipeline_model_parallel_size is not None:
                assert self.virtual_pipeline_model_parallel_size == detected_vpp_size, (
                    f"virtual_pipeline_model_parallel_size conflicts with"
                    f" pipeline_model_parallel_layout,"
                    f" ({self.virtual_pipeline_model_parallel_size=}, "
                    f" {detected_vpp_size=})"
                )
            elif detected_vpp_size > 1:
                self.virtual_pipeline_model_parallel_size = detected_vpp_size

            # Check whether the layout is valid.
            self.mtp_standalone = self.pipeline_model_parallel_layout.validate_layer_layout(
                num_layers=self.num_layers, mtp_num_layers=self.mtp_num_layers
            )

        # Uneven PP
        elif (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ):
            pipeline_parallel_size = self.pipeline_model_parallel_size
            num_layers = self.num_layers

            if self.num_layers_in_first_pipeline_stage is not None:
                if self.num_layers_in_first_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_first_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_first_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at first stage: "
                            f"{self.num_layers_in_first_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_first_pipeline_stage
                pipeline_parallel_size -= 1

            if self.num_layers_in_last_pipeline_stage is not None:
                if self.num_layers_in_last_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_last_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_last_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at last stage: "
                            f"{self.num_layers_in_last_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_last_pipeline_stage
                pipeline_parallel_size -= 1

            # Ensure you either have middle pp stages and layers or none of them.
            if bool(num_layers) != bool(pipeline_parallel_size):
                raise ValueError(
                    f"Mismatch: {num_layers} middle layers remaining but {pipeline_parallel_size} "
                    f"middle PP stages available."
                )

            # Here pipeline_parallel_size is the number of middle PP stages. If there are middle
            # PP stages, check number of layers at middle stage is divisible by middle PP size.
            if pipeline_parallel_size and not num_layers % pipeline_parallel_size == 0:
                raise ValueError(
                    f"number of layers at middle stage: {num_layers} must be divisible by"
                    f"the middle pipeline model parallel size {pipeline_parallel_size}"
                )

            # If there are middle PP stages, check number of layers
            # on each middle PP rank is divisible by VPP size.
            if pipeline_parallel_size and self.virtual_pipeline_model_parallel_size is not None:
                num_layers_per_middle_pipeline_rank = num_layers // pipeline_parallel_size
                if (
                    not num_layers_per_middle_pipeline_rank
                    % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each middle pipeline rank:"
                        f"{num_layers_per_middle_pipeline_rank} must be divisible by virtual"
                        f"pipeline parallel degree {self.virtual_pipeline_model_parallel_size}"
                    )

        elif (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            if self.virtual_pipeline_model_parallel_size is None:
                num_layers = self.num_layers

                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"number of middle layers: {num_layers} must be divisible by "
                        f"middle pipeline_model_parallel_size {self.pipeline_model_parallel_size}"
                    )
            else:
                num_layers = self.num_layers
                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"num_layers: {num_layers} after enable"
                        f"account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split must be divisible"
                        f"by pipeline_model_parallel_size "
                        f"{self.pipeline_model_parallel_size}"
                    )

                num_layers_per_pipeline_rank = num_layers // self.pipeline_model_parallel_size
                if (
                    not num_layers_per_pipeline_rank % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each pipeline rank: {num_layers_per_pipeline_rank}"
                        f"(after enable account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split) must be divisible by"
                        f"virtual_pipeline_model_parallel_size"
                        f"{self.virtual_pipeline_model_parallel_size}"
                    )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        if self.bias_activation_fusion:
            if self.activation_func not in [F.gelu, F.silu, quick_gelu]:
                raise ValueError(
                    "When bias_activation_fusion is True, activation function should be either "
                    "gelu, swiglu, or quick_geglu"
                )
            if (
                self.activation_func == F.gelu
                and not self.gated_linear_unit
                and not self.add_bias_linear
            ):
                raise ValueError(
                    "When bias_activation_fusion is True, gated_linear_unit is False "
                    "and activation function is gelu, add_bias_linear must also be True."
                )
            if self.activation_func == quick_gelu and not self.gated_linear_unit:
                raise ValueError(
                    "When bias_activation_fusion is True and activation function is quick_gelu, "
                    "gated_linear_unit must be True."
                )
            if self.glu_linear_offset != 0.0 and self.activation_func != quick_gelu:
                raise ValueError(
                    "When bias_activation_fusion is True and glu_linear_offset is non-zero, "
                    "activation function must be quick_gelu."
                )

            if self.use_te_activation_func:
                raise ValueError(
                    "bias_activation_fusion and use_te_activation_func cannot be both true. "
                    "If you use bias in MLP FC1, we recommend setting bias_activation_fusion "
                    "to True and use_te_activation_func to False."
                )

        if self.fused_residual_rmsnorm:
            if self.normalization != "RMSNorm":
                raise ValueError(
                    "fused_residual_rmsnorm is only supported when normalization is RMSNorm."
                )

        if self.use_te_activation_func:
            if self.activation_func not in (F.gelu, F.silu, F.relu):
                raise ValueError(
                    "TransformerEngine only support gelu, geglu, silu, swiglu, relu, reglu. "
                    "If you don't want to use TransformerEngine activation function, set "
                    "use_te_activation_func to False"
                )

        if self.activation_func_fp8_input_store:
            if self.activation_func != F.silu or not self.gated_linear_unit:
                raise ValueError("Storing activation input in FP8 is supported only for SwiGLU.")

        if self.apply_rope_fusion:
            if self.multi_latent_attention:
                warnings.warn(
                    "apply_rope_fusion for multi-latent attention only supports training. "
                    "It is experimental and may change in future versions."
                )
            else:
                if self.rotary_interleaved:
                    if not is_te_min_version("2.3.0"):
                        raise ValueError(
                            "rotary_interleaved does not work with apply_rope_fusion for "
                            "TE < 2.3.0. Please install TE >= 2.3.0"
                        )

                from megatron.core.models.common.embeddings.rope_utils import (
                    fused_apply_rotary_pos_emb,
                    fused_apply_rotary_pos_emb_thd,
                )

                if fused_apply_rotary_pos_emb is None and fused_apply_rotary_pos_emb_thd is None:
                    raise ValueError(
                        "apply_rope_fusion is not available. Please install TE >= 1.4."
                    )

        if self.fused_single_qkv_rope:
            if self.attention_output_gate:
                raise ValueError("fused_single_qkv_rope does not support gated attention for now.")

        if self.multi_latent_attention and self.rotary_interleaved:
            raise ValueError("rotary_interleaved does not work with multi_latent_attention.")

        # MuP (Maximal Update Parameterization) configuration
        if self.use_mup:
            # Default base_hidden_size to hidden_size (base model case, width_mult=1.0)
            if self.mup_base_hidden_size is None:
                self.mup_base_hidden_size = self.hidden_size
            assert self.mup_base_hidden_size > 0, "--mup-base-hidden-size must be positive."
            # Compute width multiplier
            self.mup_width_mult = self.hidden_size / self.mup_base_hidden_size

            # MuP attention scaling: 1/d_head instead of 1/sqrt(d_head).
            if self.softmax_scale is None:
                base_head_scale = (
                    1.0 if self.mup_base_head_dim is None else self.mup_base_head_dim**0.5
                )
                self.softmax_scale = base_head_scale / (self.kv_channels**self.mup_attn_scale_power)

            # MuP output scaling: scale logits by 1/width_mult to keep outputs O(1).
            # Only auto-set if user hasn't explicitly configured it.
            if self.mup_output_mult == 1.0 and self.mup_width_mult != 1.0:
                self.mup_output_mult = 1.0 / self.mup_width_mult

            overridden_init_methods = []
            if self.init_method is not None:
                overridden_init_methods.append("init_method")
            if self.output_layer_init_method is not None:
                overridden_init_methods.append("output_layer_init_method")
            if overridden_init_methods:
                overridden_init_methods_text = " and ".join(overridden_init_methods)
                verb = "is" if len(overridden_init_methods) == 1 else "are"
                warnings.warn(
                    "use_mup is enabled, but custom "
                    + overridden_init_methods_text
                    + f" {verb} set. This may break MuP initialization assumptions.",
                    UserWarning,
                )

        # Set the embedding init method.
        # NOTE: This block must run AFTER the MuP block above but BEFORE the init_method
        # block below. When MuP is enabled and init_method is None (the common case),
        # embedding_init_method is set here using the unscaled init_method_std, while
        # init_method (set below) gets MuP width-scaling. This ordering ensures embeddings
        # use the base (unscaled) initialization as required by MuP.
        if self.embedding_init_method_std is None:
            # By default, use the same init std as you use for every other non-output layer.
            self.embedding_init_method_std = self.init_method_std

        if self.embedding_init_method is None:
            if self.init_method is None or (self.embedding_init_method_std != self.init_method_std):
                # In this case, we set both the init method and the embedding init method to
                #  whatever std value requested (or defaulted) for the embedding_init_layer
                self.embedding_init_method = init_method_normal(self.embedding_init_method_std)
            else:
                # Replicate the current behavior where if you are not changing the std of the
                #  embedding init differently and the init method is set, we fallback to the
                #  init method for this layer. Since we are here after an OR we know that
                #  init_method is not None
                self.embedding_init_method = self.init_method

        if self.init_method is None:
            if self.use_mup:
                # MuP: scale std by 1/sqrt(width_mult).
                self.init_method = init_method_normal(
                    self.init_method_std / math.sqrt(self.mup_width_mult)
                )
            else:
                self.init_method = init_method_normal(self.init_method_std)

        if self.output_layer_init_method is None:
            if self.use_mup:
                # MuP: depth and width scaling for output layers.
                self.output_layer_init_method = mup_scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    self.mup_width_mult,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )
            else:
                self.output_layer_init_method = scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )

        if self.num_moe_experts is not None and self.add_bias_linear:
            assert (
                self.expert_tensor_parallel_size == 1
            ), "Bias in Moe is only supported when ETP==1"

        if self.moe_router_enable_expert_bias and self.moe_router_score_function not in (
            "sigmoid",
            "sqrtsoftplus",
        ):
            raise ValueError(
                "Expert bias for aux-loss-free routing only supports 'sigmoid' and 'sqrtsoftplus' "
                "score functions. Please set --moe-router-score-function to 'sigmoid' or "
                "'sqrtsoftplus', or unset --moe-router-enable-expert-bias."
            )

        if self.num_moe_experts and self.fp8:
            # TE version below 1.7.0 will raise Error when handle zeros tokens for expert
            if not is_te_min_version("1.7.0.dev0"):
                raise ValueError(
                    "Only transformer-engine>=1.7.0 supports MoE FP8 training, "
                    f"but your version is {get_te_version()}."
                )

            if self.moe_grouped_gemm and not is_te_min_version("1.11.0"):
                raise ValueError(
                    "Only transformer-engine>=1.11.0 supports FP8 grouped gemm, "
                    f"but your version is {get_te_version()}."
                )

        if self.moe_router_padding_for_fp8:
            # enable moe_router_padding_for_quantization
            warnings.warn(
                "--moe-router-padding-for-fp8 is going to be deprecated. "
                "Use --moe-router-padding-for-quantization instead."
            )
            self.moe_router_padding_for_quantization = True

        if self.moe_router_padding_for_quantization:
            if self.fp8 is None and self.fp4 is None:
                raise ValueError(
                    "fp8/fp4 must be specified when moe_router_padding_for_quantization is True."
                )

            if self.moe_token_dispatcher_type in ["allgather", "alltoall_seq"]:
                raise ValueError(
                    "allgather and alltoall_seq dispatcher does not support "
                    "moe_router_padding_for_quantization."
                )

        if (
            self.moe_router_topk == 1
            and self.moe_router_score_function == "softmax"
            and not self.moe_router_pre_softmax
            and self.moe_router_load_balancing_type != "sinkhorn"
        ):
            # Requires applying softmax before selecting the top-k when k is 1,
            # since softmax on a [num_tokens, 1] would yield a zero gradient.
            raise ValueError("Please use --moe-router-pre-softmax when topk is 1.")

        if self.moe_router_group_topk:
            if self.moe_router_topk_limited_devices:
                raise ValueError(
                    "moe_router_topk_limited_devices is deprecated and replaced by "
                    "moe_router_group_topk and moe_router_num_groups."
                )
            if not self.moe_router_num_groups:
                raise ValueError(
                    "When using group limited routing, moe_router_num_groups must be specified."
                )
            else:
                assert self.num_moe_experts % self.moe_router_num_groups == 0, (
                    f"num_moe_experts ({self.num_moe_experts}) should be divisible by "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
                assert self.moe_router_group_topk <= self.moe_router_num_groups, (
                    f"moe_router_group_topk ({self.moe_router_group_topk}) should be smaller than "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
        elif self.moe_router_topk_limited_devices:
            warnings.warn(
                "moe_router_topk_limited_devices is deprecated. Use moe_router_group_topk and "
                "moe_router_num_groups instead."
            )
            self.moe_router_group_topk = self.moe_router_topk_limited_devices
            self.moe_router_num_groups = self.expert_model_parallel_size

        if self.enable_cuda_graph or self.external_cuda_graph:
            assert (
                self.cuda_graph_impl == "none"
            ), "Do not use enable_cuda_graph or external_cuda_graph with cuda_graph_impl."
            assert (
                not self.enable_cuda_graph or not self.external_cuda_graph
            ), "enable_cuda_graph and external_cuda_graph cannot be enabled at the same time."

            if self.enable_cuda_graph:
                warnings.warn('enable_cuda_graph is deprecated, use cuda_graph_impl=local instead.')
                self.cuda_graph_impl = "local"
            if self.external_cuda_graph:
                warnings.warn(
                    'external_cuda_graph is deprecated, '
                    'use cuda_graph_impl=transformer_engine instead.'
                )
                self.cuda_graph_impl = "transformer_engine"

        if self.cuda_graph_scope is not None:
            assert self.cuda_graph_modules in (
                "full",
                None,
                [],
            ), "cuda_graph_scope and cuda_graph_modules cannot be set together."
            warnings.warn(
                "cuda_graph_scope is deprecated, use cuda_graph_modules instead.",
                DeprecationWarning,
                stacklevel=2,
            )

            # CudaGraphScope is preserved as a standalone class (not an alias of CudaGraphModule)
            # so pre-refactor checkpoint values deserialize with the correct member identity.
            # Convert to string names here so normalize_cuda_graph_modules handles them uniformly.
            def _scope_to_str(s):
                return s.name if isinstance(s, CudaGraphScope) else s

            scope = self.cuda_graph_scope
            if isinstance(scope, list):
                self.cuda_graph_modules = [_scope_to_str(s) for s in scope]
            else:
                self.cuda_graph_modules = _scope_to_str(scope)
            self.cuda_graph_scope = None

        normalized_scopes, deprecated_scopes, used_full_scope = normalize_cuda_graph_modules(
            self.cuda_graph_modules
        )
        validate_deprecated_cuda_graph_modules_migration_inputs(
            deprecated_scopes, self.cuda_graph_impl, self.inference_cuda_graph_scope
        )
        if used_full_scope:
            warnings.warn(
                "full scope is deprecated. "
                "Use empty cuda_graph_modules to capture the whole layer."
            )
        for scope, attr, value in deprecated_scopes:
            migration = get_deprecated_cuda_graph_modules_migration(
                scope, attr, value, self.cuda_graph_impl
            )
            if migration is None:
                warnings.warn(
                    f"cuda_graph_modules '{scope}' is deprecated and has no effect when "
                    "cuda_graph_impl='none'. Use cuda_graph_impl='local' with "
                    "inference_cuda_graph_scope='block' to enable inference CUDA graphs.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                continue
            migration_attr, migration_value = migration
            warnings.warn(
                f"cuda_graph_modules '{scope}' is deprecated. "
                f"Use {migration_attr}={migration_value!r} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            setattr(self, migration_attr, migration_value)
        self.cuda_graph_modules = normalized_scopes
        assert all(
            isinstance(scope, CudaGraphModule) for scope in self.cuda_graph_modules
        ), f"cuda_graph_modules must be a list of CudaGraphModule, got {self.cuda_graph_modules}."

        assert self.cuda_graph_impl in [
            "none",
            "transformer_engine",
            "local",
            "full_iteration",
        ], f"Invalid cuda graph implementation: {self.cuda_graph_impl}"

        self.inference_cuda_graph_scope = normalize_inference_cuda_graph_scope(
            self.inference_cuda_graph_scope, self.cuda_graph_impl
        )

        assert self.inference_cuda_graph_scope in ALLOWED_INFERENCE_SCOPES[self.cuda_graph_impl], (
            "Invalid inference CUDA graph scope "
            f"{self.inference_cuda_graph_scope.name!r} for cuda_graph_impl="
            f"{self.cuda_graph_impl!r}."
        )
        assert not (
            self.cuda_graph_impl == "full_iteration" and self.cuda_graph_modules
        ), 'cuda_graph_modules must be empty when cuda_graph_impl="full_iteration".'

        if self.cuda_graph_impl != "none":

            if self.cpu_offloading and self.cuda_graph_impl != "full_iteration":
                raise ValueError("CUDA graphs not supported with CPU offloading.")

            # Check cuda graph scopes for per-layer implementations.
            if self.cuda_graph_impl in ("local", "transformer_engine"):
                if self.cuda_graph_impl == "local":
                    # local impl doesn't currently distinguish between moe_preprocess or moe_router
                    # so just set both if either is specified.
                    if (
                        CudaGraphModule.moe_router in self.cuda_graph_modules
                        or CudaGraphModule.moe_preprocess in self.cuda_graph_modules
                    ):
                        if CudaGraphModule.moe_router not in self.cuda_graph_modules:
                            self.cuda_graph_modules.append(CudaGraphModule.moe_router)
                        if CudaGraphModule.moe_preprocess not in self.cuda_graph_modules:
                            self.cuda_graph_modules.append(CudaGraphModule.moe_preprocess)

                assert (
                    CudaGraphModule.moe not in self.cuda_graph_modules
                    or CudaGraphModule.moe_router not in self.cuda_graph_modules
                ), 'cuda_graph_modules must not contain both moe and moe_router.'
                if CudaGraphModule.moe_preprocess in self.cuda_graph_modules:
                    assert (
                        CudaGraphModule.moe_router in self.cuda_graph_modules
                    ), 'moe_preprocess cuda graph is only supported with moe_router cuda graph.'
                if self.num_moe_experts is None or self.num_moe_experts <= 1:
                    assert (
                        CudaGraphModule.moe not in self.cuda_graph_modules
                        and CudaGraphModule.moe_router not in self.cuda_graph_modules
                    ), 'moe cuda graph is only supported for MoE.'
                else:
                    if self.moe_layer_freq == 1 or (
                        isinstance(self.moe_layer_freq, list) and 0 not in self.moe_layer_freq
                    ):
                        assert CudaGraphModule.mlp not in self.cuda_graph_modules, (
                            'mlp cuda graph is only supported for dense layers, '
                            'but not found in the model.'
                        )
                    if (
                        self.moe_expert_capacity_factor is None
                        or not self.moe_pad_expert_input_to_capacity
                    ):
                        assert (
                            CudaGraphModule.moe not in self.cuda_graph_modules
                        ), 'moe cuda graph is only supported with drop-padding MoE.'
                        if self.moe_token_dispatcher_type == 'alltoall' and (
                            self.moe_expert_capacity_factor is not None
                            or self.moe_router_padding_for_fp8
                        ):
                            assert CudaGraphModule.moe_preprocess not in self.cuda_graph_modules, (
                                'moe_preprocess cuda graph is not supported when there are '
                                'DtoH copies and synchronizations in the preprocess step.'
                            )

            if self.recompute_granularity:
                if self.recompute_granularity != "selective":
                    assert (
                        self.cuda_graph_impl == "full_iteration"
                    ), "full recompute is only supported with full iteration CUDA graph."
                else:
                    # The recompute module should be inside or outside of the graph scope.
                    # Recompute module coverring graph scope is not allowed.
                    if (
                        self.cuda_graph_impl == "transformer_engine"
                        and "moe" in self.recompute_modules
                    ):
                        assert (
                            CudaGraphModule.moe_router not in self.cuda_graph_modules
                        ), "moe recompute is not supported with moe_router CUDA graph with: "
                        "--cuda-graph-impl transformer_engine."

                    # Graphed recompute module doesn't accept random number.
                    # full_cudagraph means either full_iteration impl or an empty per-layer scope
                    # (which captures the whole layer).
                    if self.cuda_graph_impl == "full_iteration" or not self.cuda_graph_modules:
                        full_cudagraph = True
                    else:
                        full_cudagraph = False
                    if self.attention_dropout != 0.0:
                        assert (
                            not full_cudagraph
                            and CudaGraphModule.attn not in self.cuda_graph_modules
                        ) or "core_attn" not in self.recompute_modules, (
                            "attention dropout is not supported with graphed attention "
                            "recomputation."
                        )
                    if self.hidden_dropout != 0.0:
                        assert (
                            (
                                not full_cudagraph
                                and CudaGraphModule.mlp not in self.cuda_graph_modules
                            )
                            or "mlp" not in self.recompute_modules
                        ) and (
                            (
                                not full_cudagraph
                                and CudaGraphModule.moe not in self.cuda_graph_modules
                            )
                            or "moe" not in self.recompute_modules
                        ), "hidden dropout is not supported with graphed MLP/MoE recomputation."
                    if self.moe_input_jitter_eps is not None:
                        assert (
                            not full_cudagraph
                            and CudaGraphModule.moe not in self.cuda_graph_modules
                        ) or "moe" not in self.recompute_modules, (
                            "moe_input_jitter_eps is not supported with graphed moe recomputation."
                        )

                    if (
                        self.gtp_weight_remat_size > 1
                        and self.cuda_graph_impl == "local"
                        and (self.fp8 is not None or self.fp4 is not None)
                        and self.moe_shared_expert_intermediate_size is not None
                        and not self.moe_shared_expert_overlap
                        and (
                            full_cudagraph
                            or CudaGraphModule.moe in self.cuda_graph_modules
                            or CudaGraphModule.moe_router in self.cuda_graph_modules
                        )
                    ):
                        assert "shared_experts" not in self.recompute_modules, (
                            "GTP + local CUDA graphs that capture shared_experts "
                            "(moe_router/moe scope) cannot recompute it under fp8/fp4: "
                            "te_checkpoint requires .backward(), but the local fwd-graph "
                            "warmup uses .grad(). Drop 'shared_experts' from "
                            "--recompute-modules (GTP-shard + offload instead), or use "
                            "--cuda-graph-impl full_iteration."
                        )

            if self.fine_grained_activation_offloading:
                offload_modules = set(self.offload_modules or [])
                if self.cuda_graph_impl == "local":
                    local_supported_offload_modules = {"expert_fc1", "moe_act", "fused_group_mlp"}
                    unsupported_offload_modules = offload_modules - local_supported_offload_modules
                    assert not unsupported_offload_modules, (
                        "fine-grained activation offloading with cuda_graph_impl='local' "
                        "only supports offload_modules 'expert_fc1', 'moe_act', and "
                        "'fused_group_mlp'. "
                        f"Unsupported offload_modules: {sorted(unsupported_offload_modules)}."
                    )
                    assert self.cuda_graph_modules, (
                        "fine-grained activation offloading with cuda_graph_impl='local' "
                        "is not supported with whole-layer CUDA graph capture."
                    )
                local_partial_moe_offload = (
                    self.cuda_graph_impl == "local"
                    and bool(offload_modules)
                    and offload_modules <= {"expert_fc1", "moe_act", "fused_group_mlp"}
                    and CudaGraphModule.moe not in self.cuda_graph_modules
                )
                assert (
                    self.cuda_graph_impl in ("transformer_engine", "full_iteration")
                    or local_partial_moe_offload
                ), (
                    "fine-grained activation offloading is only supported with "
                    "transformer_engine CUDA graph implementation or local CUDA graph "
                    "implementation with partial MoE offload. Local partial CUDA graphs "
                    "are supported only for expert_fc1, moe_act, or fused_group_mlp "
                    "offload when the full MoE module is not captured."
                )
                assert (
                    CudaGraphModule.moe not in self.cuda_graph_modules
                ), "Token-drop MoE is temporarily not supported with activation offloading."
                assert self.cuda_graph_warmup_steps > 0, (
                    "cuda_graph_warmup_steps must be greater than 0 when enabling "
                    "fine-grained activation offloading."
                )
                if self.cuda_graph_impl == "full_iteration":
                    assert (
                        self.fine_grained_offloading_max_inflight_offloads is not None
                        and self.fine_grained_offloading_max_inflight_offloads >= 0
                    ), (
                        "fine_grained_offloading_max_inflight_offloads must be a non-negative "
                        "integer when using fine-grained activation offloading with "
                        "full-iteration CUDA graphs"
                    )

        if self.moe_token_dispatcher_type in ["allgather"]:
            if self.variable_seq_lengths is True:
                raise ValueError(
                    f"Token dispatcher type: {self.moe_token_dispatcher_type} does not support "
                    f"variable sequence length, please use alltoall dispatcher instead."
                )

        if self.moe_permute_fusion:
            from megatron.core.transformer.moe.moe_utils import (
                fused_permute,
                fused_permute_with_probs,
                fused_sort_chunks_by_index,
                fused_sort_chunks_by_index_with_probs,
                fused_unpermute,
            )

            if (
                fused_permute is None
                or fused_permute_with_probs is None
                or fused_sort_chunks_by_index is None
                or fused_sort_chunks_by_index_with_probs is None
                or fused_unpermute is None
            ):
                raise ValueError("fused permutation is not available. Please install TE >= 2.1.0.")

        if self.overlap_moe_expert_parallel_comm:
            # TODO: remove this after we fix the hang issue with torch version < 2.6.0
            assert is_torch_min_version(
                "2.6.0"
            ), "A2A Overlap encounters hang issue with torch version < 2.6.0"
            if self.pipeline_model_parallel_size > 1:
                assert self.virtual_pipeline_model_parallel_size is not None, (
                    "If enabling EP A2A overlap, virtual_pipeline_model_parallel_size "
                    "must be specified when pipeline_model_parallel_size > 1"
                )
            # Expert model parallelism requirements
            assert (
                self.expert_model_parallel_size > 1
            ), 'overlap_moe_expert_parallel_comm is only supported with expert model parallelism'
            assert self.moe_token_dispatcher_type in [
                'alltoall',
                'flex',
            ], 'overlap_moe_expert_parallel_comm is supported with alltoall/flex token dispatcher'

            assert (
                self.recompute_granularity != 'full'
            ), 'disable full recomputation when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.recompute_method is None
            ), 'disable recomputation method when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.recompute_num_layers is None
            ), 'recompute_num_layers must be None when enabling overlap_moe_expert_parallel_comm'
            assert (
                "moe" not in self.recompute_modules
            ), 'disable moe in recompute_modules when enabling overlap_moe_expert_parallel_comm'

            # Check if bf16 or fp16 is used
            assert (
                self.bf16 or self.fp16
            ), 'overlap_moe_expert_parallel_comm is only supported with bf16 or fp16 model'

            assert (
                not self.moe_shared_expert_overlap
            ), 'disable moe_shared_expert_overlap when enabling overlap_moe_expert_parallel_comm'
            assert self.mtp_num_layers in (
                None,
                0,
                1,
            ), 'MTP supports at most one layer when enabling overlap_moe_expert_parallel_comm.'

            # NCCL EP (ncclep flex backend) mirrors hybridep's comm/compute overlap, but a few
            # configs are not yet safe under the 1F1B split and are gated here.
            if (
                self.moe_token_dispatcher_type == 'flex'
                and self.moe_flex_dispatcher_backend == 'ncclep'
            ):
                if not self.moe_ncclep_static_shape:
                    warnings.warn(
                        'overlap_moe_expert_parallel_comm with ncclep and '
                        'moe_ncclep_static_shape=False: get_permuted_hidden_states_by_experts '
                        'does a device-to-host sync that serializes the 1F1B overlap (correct, '
                        'but loses the overlap benefit). Set moe_ncclep_static_shape=True for '
                        'the overlapped path (needs the fused op on sm100+).'
                    )
                assert not (
                    self.fine_grained_activation_offloading
                    and 'expert_fc1' in (self.offload_modules or [])
                ), (
                    "overlap_moe_expert_parallel_comm with ncclep does not support offloading "
                    "'expert_fc1': it forces expert FC1 to save the raw bf16 input, which the "
                    'overlap path eagerly frees.'
                )

            if self.cuda_graph_impl != "none":
                if self.cuda_graph_impl == "transformer_engine":
                    assert (
                        CudaGraphModule.moe not in self.cuda_graph_modules
                        and CudaGraphModule.mlp not in self.cuda_graph_modules
                    ), (
                        'CUDA graph scope on moe and mlp is not '
                        'supported with overlap_moe_expert_parallel_comm'
                    )

        # Check delay_wgrad_compute compatibility
        if self.delay_wgrad_compute:
            if (
                self.schedule_method in {"dualpipev", "zb_h1"}
                or (self.schedule_method == "vanilla" and self.delay_1f1b_cooldown_wgrad_compute)
            ):
                pass
            else:
                assert (
                    self.overlap_moe_expert_parallel_comm
                ), 'overlap_moe_expert_parallel_comm must be enabled when enabling delay_wgrad_compute'
            if self.cuda_graph_impl == "transformer_engine":
                assert is_te_min_version("2.10.0"), (
                    'TE version >= 2.10.0 is required for delay_wgrad_compute with '
                    'partial cuda graph'
                )

        if self.overlap_dispatch_backward_with_experts_wgrad:
            assert not self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be disabled when enabling '
                'overlap_dispatch_backward_with_experts_wgrad.'
            )
            assert is_te_min_version(
                "2.3.0"
            ), 'TE version >= 2.3.0 is required for overlap_dispatch_backward_with_experts_wgrad'
            assert not self.delay_wgrad_compute, (
                'delay_wgrad_compute and overlap_dispatch_backward_with_experts_wgrad '
                'are mutually exclusive; use only one'
            )

        if self.ep_overlap_early_attn_memory_release:
            assert self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be enabled when enabling '
                'ep_overlap_early_attn_memory_release'
            )

        if self.context_parallel_size > 1 and self.cp_comm_type is not None:
            if isinstance(self.cp_comm_type, list):
                assert len(self.cp_comm_type) == self.num_layers, (
                    f"Length of cp_comm_type ({len(self.cp_comm_type)}) should equal to "
                    f"the total number of transformer layers ({self.num_layers})!"
                )
            else:
                assert isinstance(
                    self.cp_comm_type, str
                ), "Unsupported communication type for context parallelism!"

        assert (
            self.pipeline_model_parallel_size > 0
        ), f"Pipeline model parallel size must be larger than 0 \
            when enable --standalone-embedding-stage and --standalone-loss-stage"

        if (
            self.num_moe_experts is not None
            and self.num_moe_experts >= 32
            and not self.moe_router_dtype
        ):
            warnings.warn(
                "Using a large number of experts (e.g. >=32) without fp32 routing. "
                "Consider enabling moe_router_dtype for better numerical stability."
            )
        if self.symmetric_ar_type is not None:
            if not HAVE_PACKAGING:
                raise ImportError(
                    "packaging is not installed. Please install it with `pip install packaging`."
                )
            assert is_torch_min_version("2.7.0a0"), "Must have at least torch version 2.7 or higher"
            assert is_te_min_version("2.3.0") or get_te_version() == PkgVersion(
                "2.3.0.dev0+39c0e70"
            ), "Must have at least TE version 2.3 or higher to use symmetric memory all reduce"

        if self.no_rope_freq:
            assert not self.flash_decode, "flash_decode cannot be used with no_rope."
            if isinstance(self.no_rope_freq, int):
                assert self.num_layers % self.no_rope_freq == 0, (
                    f"no_rope_freq={self.no_rope_freq} should be "
                    f"divisible by num_layers={self.num_layers}."
                )
                # Convert integer pattern to list pattern
                # e.g. no_rope=4 with num_layers=8 becomes [0,0,0,1,0,0,0,1]
                pattern = [0] * (self.no_rope_freq - 1) + [1]
                self.no_rope_freq = pattern * (self.num_layers // self.no_rope_freq)
            else:
                assert len(self.no_rope_freq) == self.num_layers, (
                    f"Length of no_rope list ({len(self.no_rope_freq)}) must match "
                    f"the number of layers ({self.num_layers})"
                )

        if self.transformer_impl == "inference_optimized":
            assert self.normalization == "RMSNorm"
            assert not self.layernorm_zero_centered_gamma
            assert not self.add_bias_linear
            assert not self.add_qkv_bias
            assert not self.use_kitchen

        if self.experimental_attention_variant == "dsa":
            assert not self.apply_rope_fusion, "RoPE fusion is not supported for DSAttention"
            if self.context_parallel_size > 1:
                cp_comm_types = (
                    self.cp_comm_type
                    if isinstance(self.cp_comm_type, list)
                    else [self.cp_comm_type]
                )
                assert all(
                    cp_comm_type is not None
                    and cp_comm_type.replace("_", "").lower() == "allgather"
                    for cp_comm_type in cp_comm_types
                ), (
                    "DSAttention context parallelism currently supports "
                    "cp_comm_type=allgather only."
                )

        if self.inference_fuse_tp_communication:
            assert self.transformer_impl == "inference_optimized", (
                "inference_fuse_tp_communication is only supported "
                "for inference_optimized transformer implementation."
            )
            assert (
                self.num_moe_experts is None
            ), "--inference-fuse-tp-communication is not supported for MoE models."

        if self.inference_disable_triton_nvls_kernels:
            assert self.transformer_impl == "inference_optimized", (
                "inference_disable_triton_nvls_kernels is only supported "
                "for inference_optimized transformer implementation."
            )

        if self.flash_attention_version is not None:
            assert self.flash_attention_version in (2, 3, 4), (
                "flash_attention_version must be one of 2, 3, or 4, got "
                f"{self.flash_attention_version}"
            )

        if self.batch_invariant_mode:
            assert (
                self.attention_backend == AttnBackend.flash
            ), "Batch invariant mode only supports FlashAttention (--attention-backend flash)"
            # The training (TransformerEngine) and inference attention paths must run
            # the same FlashAttention kernel, so the version cannot be left to each
            # path's autodetection. FlashAttention-2 is excluded because it does not
            # expose the fixed num_splits schedule the batch-invariant kernels require.
            assert self.flash_attention_version in (3, 4), (
                "Batch invariant mode requires --flash-attention-version 3 or 4 so the "
                "training and inference attention paths run the same batch-invariant "
                f"FlashAttention kernel (got {self.flash_attention_version})."
            )
            # Context parallelism routes through TE's FA2 fwd/bwd kernels directly, which
            # cannot be pinned to another version; dropout is not batch-invariant.
            assert (
                self.context_parallel_size == 1
            ), "Batch invariant mode does not support context parallelism"
            assert (
                self.attention_dropout == 0.0
            ), "Batch invariant mode does not support attention dropout"


def field_specs_from_parser(skip: set = None):
    parser = argparse.ArgumentParser(description='Adaptor Arguments', allow_abbrev=False)
    parser = add_adaptor_args(parser)

    skip = skip or set()
    specs = {}
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        name = action.dest
        if name in skip:
            continue

        # get the argument type
        if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            typ = bool
        elif action.nargs in ("*", "+") or isinstance(
            action, (argparse._AppendAction, argparse._AppendConstAction)
        ):
            typ = list
        else:
            typ = action.type or (type(action.default) if action.default is not None else str)

        # get the default value
        default = action.default
        if isinstance(default, (list, dict, set)):
            snapshot = type(default)(default)
            specs[name] = (typ, field(default_factory=lambda s=snapshot: type(s)(s)))
        else:
            specs[name] = (typ, default)
    return specs


def transformer_config_init_wrapper(init_func, extra_field_specs):
    """
    extra_field_specs: dict[name -> (type, default)]
      default can be a normal value, or it can be dataclasses.field(default_factory=...)
    """
    known_extra = set(extra_field_specs)

    @wraps(init_func)
    def wrapper(self, *args, **kwargs):
        # pop the new fields out of kwargs
        extras = {k: kwargs.pop(k) for k in list(kwargs) if k in known_extra}

        try:
            adaptor_args = get_adaptor_args()
        except AssertionError:
            adaptor_args = None

        # construct a dataclass with new fields
        new_fields = []
        for name, (typ, default) in extra_field_specs.items():
            if isinstance(default, type(field())):
                new_fields.append((name, typ, default))
            else:
                new_fields.append((name, typ, field(default=default)))
        self.__class__ = _make_picklable_dataclass(self.__class__, new_fields)

        # set value for extra attrs
        for name, (typ, default) in extra_field_specs.items():
            if name in extras:
                setattr(self, name, extras[name])
            elif adaptor_args is not None and hasattr(adaptor_args, name):
                setattr(self, name, getattr(adaptor_args, name))
            elif isinstance(default, type(field())):
                factory = default.default_factory
                setattr(self, name, factory() if factory is not MISSING else default.default)
            else:
                setattr(self, name, default)

        init_func(self, *args, **kwargs)

    return wrapper


# Skip existing TransformerConfig fields to avoid conflicts
existing_attrs = {f.name for f in MegatronCoreTransformerConfig.__dataclass_fields__.values()}
extra_field_specs = field_specs_from_parser(skip=existing_attrs)
transformer_config_init_func = transformer_config_init_wrapper(
    MegatronCoreTransformerConfig.__init__, extra_field_specs
)
mla_transformer_config_init_func = transformer_config_init_wrapper(
    MegatronCoreMLATransformerConfig.__init__, extra_field_specs
)
