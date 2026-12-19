from .pipeline_parallel.pipeline_feature import PipelineFeature
from .pipeline_parallel.ripipe_feature import RiPipeFeature
from .tensor_parallel.parallel_linear_feature import ParallelLinearFeature
from .tensor_parallel.gtp_feature import GTPFeature
from .optimizer.optimizer_feature import OptimizerFeature
from .communication.gradient_compress_feature import GradientCompressFeature
from .communication.quantize_comm_feature import QuantizeCommFeature
from .recompute.activation_function import RecomputeActivationFeature
from .basic.megatron_basic import MegatronBasicFeature
from .basic.minimum_basic import MinimumBasicFeature
from .transformer.hyper_connection_feature import HyperConnectionFeature
from .moe.sync_free_moe_feature import SyncFreeMoeFeature
from .moe.ultraep_feature import UltraEPFeature
from .transformer.dsa_feature import DSAFeature
from .moe.mega_moe_feature import MegaMoeFeature
from .moe.echo_expert_feature import EchoExpertFeature
from .moe.expert_placement_feature import ExpertPlacementFeature


ADAPTOR_FEATURES = [
    PipelineFeature(),
    RiPipeFeature(),
    OptimizerFeature(),
    ParallelLinearFeature(),
    GradientCompressFeature(),
    QuantizeCommFeature(),
    RecomputeActivationFeature(),
    MegatronBasicFeature(),
    GTPFeature(),
    MinimumBasicFeature(),
    HyperConnectionFeature(),
    SyncFreeMoeFeature(),
    UltraEPFeature(),
    DSAFeature(),
    MegaMoeFeature(),
    EchoExpertFeature(),
    ExpertPlacementFeature(),
]
