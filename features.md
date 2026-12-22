# Hcu Megatron

## 项目介绍
本项目通过替换megatron的函数或类，引入新的特性或者实现更好的性能。替换的函数或类注册在hcu_megatron/adaptor/megatron_adaptor.py。

+ 支持函数替换

```
from ..core.distributed.finalize_model_grads import _allreduce_word_embedding_grads
MegatronAdaptation.register('megatron.core.distributed.finalize_model_grads._allreduce_word_embedding_grads',
                            _allreduce_word_embedding_grads)
```
以上代码将megatron的_allreduce_word_embedding_grads替换为自定义的_allreduce_word_embedding_grads。

+ 支持类替换

```
from ..core.transformer.transformer_config import TransformerConfig, MLATransformerConfig

# Transformer config
MegatronAdaptation.register('megatron.core.transformer.transformer_config.TransformerConfig',
                            TransformerConfig)
MegatronAdaptation.register('megatron.core.transformer.transformer_config.MLATransformerConfig',
                            MLATransformerConfig)
```
以上代码将megatron的TransformerConfig和MLATransformerConfig替换为自定义类型。

+ 支持基类替换
```
from megatron.core.extensions.transformer_engine import TEGroupedLinear

if int(os.getenv("GROUPED_GEMM_BatchLinear", '0')):
    TEGroupedLinear.__bases__ = (te.pytorch.BatchLinear,)
```
以上代码将TEGroupedLinear的父类替换为te.pytorch.BatchLinear。

+ 支持增加修饰器
```
MegatronAdaptation.register('megatron.core.transformer.moe.moe_utils.permute',
                            torch.compile(mode='max-autotune-no-cudagraphs'),
                            apply_wrapper=True)
MegatronAdaptation.register('megatron.core.transformer.moe.moe_utils.unpermute',
                            torch.compile(mode='max-autotune-no-cudagraphs'),
                            apply_wrapper=True)
```
以上代码对permute和unpermute函数增加修饰器，效果如下:
```
@torch.compile(mode='max-autotune-no-cudagraphs')
def permute(
    tokens,
    routing_map,
    num_out_tokens: Optional[int] = None,
    fused: bool = False,
    drop_and_pad: bool = False,
):

@torch.compile(mode='max-autotune-no-cudagraphs')
def unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    restore_shape: torch.Size,
    probs: torch.Tensor = None,
    routing_map: torch.Tensor = None,
    fused: bool = False,
    drop_and_pad: bool = False,
):
```

### 项目支持内存缓存ckpt
+ 在大模型训练过程中如果需要使用内存缓存ckpt提升性能，需要在脚本中加入如下参数：
```
--use-ckpt-memory-cache
```
+ 注意事项:
1. 开启内存缓存ckpt功能后还需要一个python包和启动hyckptd进程，联系赵煜要
2. pip install hyckpt-1.0.1-py3-none-any.whl  安装到conda环境中
3. 启动hyckptd 进程 mpirun -pernode -hostfile 主机名文件 hyckptd可执行程序 --log 日志文件路径

### 交错式1f1b流水线支持[moe a2a通信计算overlap](https://mp.weixin.qq.com/s?__biz=MzU2NzkyMzUxMw==&mid=2247550702&idx=2&sn=9f6bb8ea72475aa833bfd73718f03530&chksm=fdb928e884341e81762eeaffbc3d00a3023e4543001b5448f259977b8bf0e4603448db75360e&mpshare=1&scene=1&srcid=0306blxvLHplbcAOqnznmXiQ&sharer_shareinfo=962faa39bc50b5544c96cf846186f076&sharer_shareinfo_first=962faa39bc50b5544c96cf846186f076&version=4.1.20.70286&platform=mac#rd)
+ 项目支持moe a2a 通算overlap，实现计算掩盖全部或部分a2a通信。具体见[流水线并行](./docs/features/pipeline-parallel.md)

### 1f1b流水线支持拆分cooldown阶段梯度计算
+ 项目支持对1f1b流水线cooldown阶段的参数/激活值梯度计算进行拆分，提升小batch情形下的训练性能。具体使用说明见[流水线并行](./docs/features/pipeline-parallel.md)

### 项目支持dualpipev
+ 项目支持dualpipev。具体使用说明见[流水线并行](./docs/features/pipeline-parallel.md)

### 项目支持ZB-H1流水线
+ 项目支持ZB-H1流水线调度，可提升小batch情形下训练性能。具体使用说明见[流水线并行](./docs/features/pipeline-parallel.md)

### 项目支持RiPipe重计算独立调度
+ 项目支持基于交错式流水线的RiPipe重计算独立调度，将重计算与反向传播解耦，提供两种模式：
  1. **Bubble 模式（`--recompute-in-bubble`）**：利用流水线气泡执行部分微批次的重计算，在较低性能开销下降低显存占用。
  2. **Advance 模式（`--recompute-in-advance`）**：在等待下游梯度期间提前执行重计算，减少流水线气泡，提升训练吞吐。
+ 具体配置示例及使用限制见[RiPipe独立重计算调度](./docs/features/pipeline-ripipe.md)。

### 项目支持UltraEP
+ 项目支持基于冗余专家副本的MoE在线负载均衡及自动调优。具体使用说明见[UltraEP](./docs/features/ultraep.md)


### 项目支持量化通信
+ 项目支持量化通信，对all-to-all通信数据进行低精度表示，减少通信量。具体见[all2all量化通信](./docs/features/quantize-all2all.md)


### 项目支持参数副本复用
+ 项目支持参数副本复用，主要在BF16的训练场景使用，前向计算开始前，将FP32的参数保存转换为BF16并保存Residual，优化器更新前基于BF16和Residual恢复FP32参数并进行更新。具体见[参数副本复用](./docs/features/param-reuse.md)

### 项目支持edgc
+ 项目支持PowerSGD低秩分解与误差反馈机制，能够根据训练阶段、系统环境及各流水线层的梯度熵变化，动态调整梯度压缩率。在显著降低通信开销的同时，有效保留关键梯度信息，兼顾训练效率与模型收敛精度。具体见[edgc](./docs/features/edgc.md)介绍

### 项目支持指定重计算层
+ megatron支持对所有transformer/mtp层进行重计算，该情形下模型训练显存占用小，但是训练性能通常较差。为了在显存满足要求的同时，提高模型训练性能，hcu megatron支持对指定tranformer/mtp层进行重计算。使用该重计算方式，需要开启以下参数：
```
--recompute-granularity full
--recompute-layer-ids 0 4 8 12   # 对第0、4、8和12 transformer层进行重计算（从0开始对tranformer层进行编号）。数值可调整
--recompute-mtp-layer-ids 0    # 对第0 mtp层进行重计算（从0开始对mtp层进行编号）。数值可调整
```
+ 注意事项：
1. recompute-layer-ids的给定值范围为[0, N<sub>total_layers</sub>-1]，N<sub>total_layers</sub>为模型中transformer层数;
2. recompute-mtp-layer-ids的给定值范围为[0, N<sub>total_mtp_layers</sub>-1]，N<sub>total_mtp_layers</sub>为模型中mtp层数;
3. recompute-layer-ids/recompute-mtp-layer-ids允许同时设置，或只设置一个。如不设置，相应网络层不进行重计算；
4. 不允许设置recompute-method参数。

### 项目支持sync-free moe
MoE中的动态形状会触发CPU-GPU同步，造成显著的CPU开销，影响模型训练性能。本项目提供两种sync-free moe实现：（1）基于turbo的sync-free moe；(2) 基于te融合op的sync-free moe。
#### **基于turbo的sync-free moe**
该实现参考amd primus，通过分级融合策略，逐步消除MoE流水线中CPU-GPU同步开销，提升训练吞吐。本项目支持三种级别融合程度，级别越高，消除的同步环节越多。<br>
Stage 1：启用 router 与 permutation 的融合，消除这两处的 CPU 同步。<br>
Stage 2：在 Stage 1 基础上，加入无同步的 DeepEP dispatch 与 Turbo grouped GEMM。<br>
Stage 3：在 Stage 2 基础上，进一步融合激活函数（use_turbo_fused_act_with_probs），实现全流水线无同步。<br>

使用该sync-free moe实现需要在训练脚本中增加以下参数：
```
--enable-sync-free-moe
--turbo-sync-free-moe-stage 1  # 表示融合级别，取值为1、2或3。如果使用turbo sync free moe，必须指定该参数
```
在turbo-sync-free-moe-stage大于1时，需要使用无同步的deepep或turbo deepep，需要额外增加以下参数：
```
--moe-token-dispatcher-type flex
--moe-flex-dispatcher-num-sms 36   # 整型。表示分配给 deepep/turbo deepep的sm数量，数值可调整；
--sync-free-moe-backend turbo  # 指定moe通信后端，deepep: 使用deepep; turbo: 使用turbo deepep;
--turbo-deepep-use-comm-stream # 可选参数。在turbo-sync-free-moe-stage大于1并且sync-free-moe-backend=turbo时有效；启用后，turbo deepep 会使用内部流来执行 dispatch/combine。
```
在turbo-sync-free-moe-stage大于1时，支持moe模型开启full_iteration cuda graph，此时需要增加一下参数：
```
--cuda-graph-impl full_iteration
--no-check-for-nan-in-loss-and-grad
--no-overlap-p2p-communication
--cuda-graph-warmup-steps 5   # 进行cuda graph捕获前运行的迭代步数，可调整
```
#### **基于te融合op的sync-free moe**
该方式结合te device grouped gemm和无同步的deepep(或turbo deepep)实现sync-free moe，使用时需指定以下参数：
```
--enable-sync-free-moe
--use-transformer-engine-op-fuser
--moe-token-dispatcher-type flex
--moe-flex-dispatcher-num-sms 36   # 整型。表示分配给 deepep/turbo deepep的sm数量，数值可调整；
--sync-free-moe-backend turbo  # 指定moe通信后端，deepep: 使用deepep; turbo: 使用turbo deepep;
```
使用该sync-free moe实现，同样支持开启full_iteration cuda graph。

**注意事项**<br>
+ sync-free-moe-backend为deepep时，如果使用fp8或者fp4训练时，不支持开启moe-router-padding-for-quantization，否则会引入D2H操作，导致cuda graph捕获异常。

### 训练数据可视化
+ 项目支持对pipeline调度数据进行可视化，该功能参考[amd primus](https://github.com/AMD-AGI/Primus/blob/main/tools/visualization/pp_vis/README.md)项目。使用该功能，需要增加以下参数:
```
--dump-pp-data
--dump-pp-data-step-start  <int>                     # 开始迭代步，输出结果包含该步。可选参数，默认为3
--dump-pp-data-step-end  <int>                       # 结束迭代步，输出结果不包含该步。可选参数，默认为4
--dump-pp-data-dir <dir to write pp schedule data>   # 数据保存目录。可选参数，模型为<工作目录>/pp_data
```

### 项目支持 Mega MoE
+ 项目支持Mega MoE，将MoE层的all-to-all 通信与 grouped GEMM 融合，该功能参考[AMD Primus](https://github.com/AMD-AGI/Primus-Turbo/blob/main/docs/README_Mega_MoE.md)项目，使用如下参数开启：
```
--enable-mega-moe
```

### 项目支持 Muon优化器的Transformer Engine Newton–Schulz 实现
+ Muon 在更新二维权重时，需要对梯度执行 Newton–Schulz（NS）正交化。本特性为 Muon 的 `distributed` TP 模式接入 Transformer Engine（TE）的分布式 NS，作为现有实现的可选替代，在优化器更新占比较高的场景降低耗时，提高训练性能。开启方法：
```
--optimizer muon \
--muon-tp-mode distributed \
--newton-schulz-tp-impl transformer_engine
```

### 项目支持TAOT
+ 项目支持基于拓扑感知规划和临时专家副本的MoE专家并行负载均衡方案。具体使用说明见[TAOT](./docs/features/taot.md)

### 项目支持MoE模型同时开启ep overlap和full recomputation
针对MoE模型，在开启ep overlap加速模型训练时，项目支持额外开启full recomputation，用以降低显存占用。<br>
项目实现了两种ep overlap和full recomputation的结合方案。
+ 第一种方案如下图所示，该方案中一次前反向计算中的重计算与反向计算属于同一transformer layer，由于重计算与反向计算的依赖关系，只能掩盖2/3的a2a通信。

<div align="center">
  <img src="./docs/source/images/ep_overlap_full_recomputation_1.png" alt="示例图" style="width: 90%; height: auto;" />
  <p>ep overlap和full recomputation结合方案一</p>
</div>

+ 第二种方案如下图所示，该方案对计算/通信调度进行了调整，提前一层transformer layer的重计算，可以解除一次前反向计算中重计算/反向计算依赖关系，最终能掩盖的更多的a2a通信。对于有N层layer的transformer block，该方案能掩盖 $\frac{6N - 2}{6N}$ 的a2a通信。**需要注意的是该方案仅适用于 $N > 1$ 的场景。**

<div align="center">
  <img src="./docs/source/images/ep_overlap_full_recomputation_2.png" alt="示例图" style="width: 90%; height: auto;" />
  <p>ep overlap和full recomputation结合方案二</p>
</div>

使用该特性需要在脚本中增加以下参数：
```
--integrate-recompute-to-ep-comm-overlap
```
如果使用第二种调度方案，需要额外增加以下参数：
```
--ep-overlap-early-recompute
```
