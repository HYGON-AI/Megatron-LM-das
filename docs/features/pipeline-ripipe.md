# RiPipe 独立重计算调度（Recompute Independent Pipelining）

常规激活重计算由反向传播触发，需要等待下游阶段返回梯度。重计算本身只依赖前向输入。RiPipe 利用 PyTorch 的 `saved_tensors_hooks` 将重计算与反向传播分开调度，在等待梯度时提前执行重计算。

- **Bubble** 在选定的微批次上重算，减少需要保留的激活，适用于原本未开启重计算的训练。
- **Advance** 提前执行 block 重计算，缩短反向传播的等待时间。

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

除最后一个虚拟阶段外，Advance 按 block 策略提前重算各虚拟阶段的首个解码器层。
最后一个 PP rank 的最后一个虚拟阶段在前向后紧接反向，因此关闭重计算并保留激活。与普通 block 相比，这会减少重算量，也可能提高末卡的显存峰值。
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

Bubble 和 Advance 互斥，对完全重计算（`full/block`）的配置要求不同。

| 模式 | `full/block` 配置要求 |
| --- | --- |
| Bubble | RiPipe 内部配置 block 重计算并选择微批次。不要额外指定 `--recompute-method block` 或 `--recompute-num-layers`。 |
| Advance | 依赖 block 重计算，使用 `--recompute-granularity full --recompute-method block --recompute-num-layers 1`。 |

两种模式均有以下限制。

- 不支持完全重计算 `uniform` 和选择性重计算（`selective`）。当前版本未提供独立的自适应选择性重计算开关。
- 必须启用梯度归约对齐和 P2P 通信重叠，不能指定 `--no-align-grad-reduce` 或 `--no-overlap-p2p-communication`。
- 不支持 FP8/FP4 的 Transformer Engine 检查点路径、分布式保存激活、swap-attention 和 MoE 专家并行通信重叠。

Bubble 还不支持 MoE 自适应激活重计算和 MoE 整层重计算。微批次数较少时，调度器可能找不到适合重算的微批，此时不会节省激活显存。
