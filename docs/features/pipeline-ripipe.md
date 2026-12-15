
# 重计算流水线独立调度RiPipe（Recompute independent Pipelining）
## RiPipe功能是什么？

在目前的流水线调度中，重计算由反向计算触发，与反向计算绑定在一起调度，意味着重计算需要等待下一个stage返回梯度才可以开始计算。然而重计算并不需要用到反向计算的梯度，这导致bubble的增多和性能的下降。RiPipe是一个在标准的交错式流水线并行基础上优化的深度学习训练调度器。在未开启重计算的模式中，它通过流水线bubble中“偷跑”重计算任务，在极小的性能开销代价下带来减少显存节省。在开启重计算的模式中，它通过提前执行重计算任务，来减少流水线气泡，带来性能提升。


## RiPipe功能实现原理
为了将重计算和反向计算独立调度，需要将重计算的调度修改为由调度器主动触发，并修改调度器，将重计算作为一个调度单元加入到调度器中，这使我们获得了自由地插入或去除部分重计算的能力，进而可以在内存和性能方面做出优化。通过torch的saved_tensors_hooks实现一种新的重计算方法，在反向计算前合适的时机主动触发或者直接去除部分重计算，从而实现对内存或性能的优化。

RiPipe通过智能的重计算策略来减少内存使用和提高训练效率。该功能包含两种主要模式：

1. **recompute-in-advance**：提前重计算模式，通过提前执行重计算来减少流水线气泡
2. **recompute-in-bubble**：气泡重计算模式，利用流水线中的气泡时间进行重计算

## 流水线配置

RiPipe 要求交错流水线并行，物理流水线并行度 PP 和每个 rank 的虚拟阶段数 VPP 均须大于 1。
PP 不固定为 8。以下示例使用 PP4、VPP2，共 8 个虚拟阶段。实际 PP 还需满足设备数、模型切分和微批次约束。

先设置 `--pipeline-model-parallel-size 4`，再从下表**选择一种**切分方式，最后选择一种重计算模式。
不要同时指定 layout、每个 rank 的虚拟阶段数和每个虚拟阶段的层数。

| 切分方式 | 模型层数 | 追加参数 |
| --- | --- | --- |
| 每个虚拟阶段 1 层 | 8 | `--num-layers-per-virtual-pipeline-stage 1` |
| 显式 VPP | 8 | `--num-virtual-stages-per-pipeline-rank 2` |
| 均匀 layout | 8 | `--pipeline-model-parallel-layout 'Et\|t\|t\|t\|t\|t\|t\|tL'` |
| 非均匀 layout | 10 | `--pipeline-model-parallel-layout 'Ett\|t\|t\|t\|t\|t\|t\|ttL'` |
| 显式 VPP，首个 rank 分配 4 层 | 10 | `--num-virtual-stages-per-pipeline-rank 2 --decoder-first-pipeline-num-layers 4` |

旧示例中的 `--virtual-pipeline-model-parallel-size 2` 为显式 VPP 的别名，二者任选其一。
使用 layout 时，`E`、`t`、`L` 分别表示嵌入、解码器层和损失层。请给 layout 加引号，避免 shell 将竖线解释为管道。
例如 32 层模型使用 PP8、每个虚拟阶段 1 层时，Megatron 自动推导 VPP4。

## 重计算模式

### Advance

按 block 策略对每个有解码器层的虚拟阶段选择首层，提前执行重计算。最后一个虚拟阶段紧接反向，不提前重算。
`--recompute-num-layers 1` 指每个阶段的重算层数。使用 layout 或显式 VPP 时，阶段内可有多层，其余层正常保留激活。
如果直接指定 `--num-layers-per-virtual-pipeline-stage`，Advance 要求该值为 1。

```bash
--schedule-method ripipe --recompute-in-advance \
--recompute-granularity full --recompute-method block \
--recompute-num-layers 1
```

### Bubble

只在调度器选中的微批次上对本地解码器层执行重算。非均匀切分按各阶段实际层数执行。
不要额外传入常规重计算参数，包括 `--recompute-method block` 和 `--recompute-num-layers`。

```bash
--schedule-method ripipe --recompute-in-bubble
```

## 兼容性限制

- 两种模式互斥，均要求启用 P2P 通信重叠和梯度归约对齐。
- 两种模式均不兼容 uniform、选择性重计算和自适应选择性重计算。
- 两种模式均不支持 FP8/FP4 的 Transformer Engine 检查点路径、swap-attention、分布式保存激活和 MoE 专家并行通信重叠。这些组合在启动时会报错。
- Bubble 还不兼容 MoE 自适应激活重计算和 MoE 整层重计算。微批次数较少时，调度器可能找不到适合重算的微批，此时不会节省激活显存。
- 如需普通 block 重计算，移除 `--schedule-method ripipe` 和 RiPipe 模式开关，保留常规 full/block 参数。
