# 广义张量并行（GTP）词表优化

## 适用场景

广义张量并行（Generalized Tensor Parallelism，GTP）允许权重的分片数大于计算时的张量并行度（TP）。当 GPT 训练受单卡显存限制，尤其是词表较大、输入嵌入和输出投影占用较多显存时，可以增加权重分片数，在保持 TP 不变的情况下减小每张卡常驻的权重和梯度。

本特性面向使用标准词嵌入和输出层的 GPT 训练，支持输入、输出权重共享或独立。**原生 GTP 决定权重如何分片，词表优化开关决定如何使用这些分片。** 仅开启词表优化开关不会增加权重分片数。分片会增加通信，建议同时比较单卡峰值显存和稳态吞吐。

## 实现原理

Megatron 在 TP 分片的基础上沿 GTP 维度继续切分权重。常规计算需要临时收集同一 TP 分片内的权重。对于词表层，可以把 token 和隐藏状态发给持有对应词表行的 rank，直接在本地权重上计算，减少权重重建和中间张量的显存开销。

| 优化位置         | 实现方式                                                                                                                                                                                                                  |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 输入嵌入         | 在 GTP 组内收集 token ID，每个 rank 只查本地有效词表行，屏蔽分片补齐行，再用 Reduce-Scatter 将结果返回给对应的 rank。开启 SP 时按序列切分输出。                                                                           |
| 输出投影与交叉熵 | 按块计算本地 logits，用 FP32 累计每个 token 的统计量。先归约最大值，再将指数和与目标分数合并归约，无需拼出完整词表的 logits。                                                                                             |
| 反向传播         | 当本地 logits 能放入单个分块，且满足单流水段（PP=1）、常规调度、关闭激活重算和卸载等条件时，FP16/BF16 的 Triton 融合路径可直接复用前向 logits。其他情况按块重算。输入与输出共用同一参数时，两路梯度汇合后只通知一次 DDP。 |
| 通信与同步       | 分片查词和损失统计的通信限制在当前流水段。实际数据并行（DP）通信组只有一个 rank，且未启用分布式优化器、梯度归约重叠或动态梯度压缩等功能时，可跳过冗余的 All-Reduce。梯度就绪事件等待、拷贝、检查和缩放仍按原流程执行。    |

[GTPFeature](../../hcu_megatron/features_manager/tensor_parallel/gtp_feature.py) 根据词表开关注册 5 个补丁。[GPT 模型](../../hcu_megatron/core/models/gpt/gpt_model.py)负责初始化和输出后处理，[张量并行层](../../hcu_megatron/core/tensor_parallel/layers.py)负责嵌入和输出投影，[梯度缓冲区](../../hcu_megatron/core/distributed/param_and_grad_buffer.py)负责梯度同步。查词、分片交叉熵和 Triton 内核位于 [generalized_tensor_parallelism](../../hcu_megatron/core/tensor_parallel/generalized_tensor_parallelism/)。

## 使用方式

### 配置 GTP

在支持原生 GTP 的 DAS 训练环境中，使用 Transformer Engine 2.19 及以上版本。总权重分片数必须是 TP 的正整数倍，`GTP = 总权重分片数 / TP`。**只有 GTP > 1 且词表权重已由原生 GTP 分片时，才能启用本地分片计算。**

启用 GTP 时，保持 `--ddp-average-in-collective` 关闭，分布式优化器实例数保持为 1，`--ckpt-format` 选用 `torch_dist` 或 `torch`。

以单机八卡 `TP=2 GTP=4 DP=1 PP=1 CP=1 SP=0`、微批大小为 1、序列长度为 512 的定长训练为例，按下表设置 Megatron 训练参数。

| 训练参数                              | 示例值 | 说明                                                                                                           |
| ------------------------------------- | ------ | -------------------------------------------------------------------------------------------------------------- |
| `--tensor-model-parallel-size`        | 2      | 每个张量并行组使用 2 张卡。                                                                                    |
| `--tensor-parallel-num-weight-shards` | 8      | 总权重分片数为 `TP × GTP`，每个 TP 分片再切成 4 份。                                                           |
| `--gtp-shard-vocab`                   | 开启   | 使用本地词表分片计算输入嵌入和交叉熵，支持共享或独立的输入、输出权重。                                         |
| `--gtp-shard-tied-vocab`              | 关闭   | 仅在输入和输出共享权重时启用。可用它替代 `--gtp-shard-vocab`，将优化限定为共享词表。                           |
| `--gtp-vocab-token-bound`             | 512    | 训练时每个 rank 在上下文并行（CP）切分后、序列并行（SP）切分前的单个微批 token 数上界。默认值 0 表示动态协商。 |

两个词表开关默认均关闭，同时指定时按 `--gtp-shard-vocab` 生效。要复现下文的独立权重配置，两组都加 `--untie-embeddings-and-output-weights`，仅优化组加 `--gtp-shard-vocab`。

固定长度且均匀切分时，上界取 `微批大小 × 序列长度 / CP`，无需再除以 TP。例如微批大小为 1、序列长度为 512 时，CP=1 取 512，CP=2 取 256。指定正数可省去训练时逐微批的长度协商。同一 GTP 组必须设置相同的上界，实际 token 数超出上界会报错。变长训练可保留默认值 0。评估和推理按实际输入协商容量。

### 生效条件与回退

- **模型初始化**时，输入段和输出段分别要求标准的 `VocabParallelEmbedding` 和 `ColumnParallelLinear`。启用独立词表并行、Flux 并行线性层、DualPipeV、MTP、延迟嵌入权重梯度计算、FP8/FP4、CUDA Graph、FSDP 或 `--overlap-param-gather` 等配置时，模型沿用原有词表路径。
- **输出层**在提供标签且保留并行输出时可直接计算分片交叉熵。推理、无标签、请求完整 logits、使用自定义 `output_processor`、MuP 或 `--cross-entropy-loss-fusion` 等场景沿用原有输出处理，按需恢复当前 TP 分区的有效词表权重。输入端仍可使用分片查词。

### 数值验证

在已配置 DAS 环境的工程根目录运行[词表单元测试](../../tests/unit_tests/tensor_parallel/test_generalized_tensor_parallelism.py)。第一条命令运行单进程测试，分布式用例会跳过。第二条命令在 4 张 HCU 上额外验证共享词表的查词结果、逐 token 损失和权重梯度，覆盖 SP 开启和关闭两种情况。

```bash
python3 -m unittest discover -s tests/unit_tests/tensor_parallel -p 'test_generalized_tensor_parallelism.py' -v

PYTHONPATH="$PWD:$PWD/3rdparty/Megatron-LM:${PYTHONPATH:-}" \
python3 -m torch.distributed.run --standalone --nproc-per-node=4 --module unittest discover \
    -s tests/unit_tests/tensor_parallel -p 'test_generalized_tensor_parallelism.py' -v
```

### 单机八卡训练示例

在已加载 DTK 和 DAS 训练环境的八卡 HCU 节点上，从工程根目录执行以下脚本。示例使用模拟数据和共享词表权重，按 `TP=2 GTP=4` 训练 10 步，无需准备数据集或分词器文件。

```bash
#!/usr/bin/env bash
export PYTHONPATH="$PWD:$PWD/3rdparty/Megatron-LM:${PYTHONPATH:-}"
export MEGATRON_LAUNCH_BACKEND=torchrun CUDA_DEVICE_MAX_CONNECTIONS=1
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-4}

python3 -m torch.distributed.run --standalone --nproc-per-node=8 pretrain_gpt.py \
    --tensor-model-parallel-size 2 --tensor-parallel-num-weight-shards 8 \
    --pipeline-model-parallel-size 1 --context-parallel-size 1 \
    --gtp-shard-vocab --gtp-vocab-token-bound 512 \
    --num-layers 8 --hidden-size 1024 --ffn-hidden-size 4096 --num-attention-heads 16 \
    --seq-length 512 --max-position-embeddings 512 \
    --position-embedding-type rope --rotary-base 10000000 --qk-layernorm \
    --normalization RMSNorm --norm-epsilon 1e-6 --swiglu --disable-bias-linear \
    --bf16 --transformer-impl transformer_engine \
    --mock-data --tokenizer-type NullTokenizer --vocab-size 32000 \
    --micro-batch-size 1 --global-batch-size 8 --num-workers 0 \
    --seed 1234 --dataloader-type single --attention-dropout 0 --hidden-dropout 0 \
    --optimizer adam --lr 1e-4 --min-lr 1e-5 --lr-decay-style cosine --lr-decay-iters 10 \
    --train-iters 10 --log-interval 1 --log-memory-interval 10 \
    --eval-interval 10 --eval-iters 1 --save-interval 10 --ckpt-format torch_dist
```

检查启动日志中的 `gtp_weight_remat_size` 是否为 `4`、`gtp_shard_vocab` 是否为 `True`。训练应完成 10 步，每步的 `lm loss` 均为有限值，`number of skipped iterations` 和 `number of nan iterations` 均为 0。

### 对比显存和速度

1. **固定训练条件。** 两组使用相同的模型、数据、精度、批大小和训练步数。保持 TP、PP、CP 和 SP 不变，按 `TP × GTP × DP × PP × CP = 8` 调整 DP。
2. **测试无 GTP 基线。** 将总权重分片数设为 TP，关闭词表优化。上述示例的分片数为 2，对应 `GTP=1 DP=4`。
3. **测试优化 GTP。** 将总权重分片数改为 8，开启词表优化，对应 `GTP=4 DP=1`。
4. **统计结果。** 每组训练 100 步，检查 loss 是否为有限值，记录 NaN 和跳步次数。训练总时间包含全部 100 步。稳态吞吐等于每步处理的 token 数除以第 6～100 步的平均步时（秒）。峰值 allocated 和 reserved 分别取八张卡中的最大值。

若要单独衡量词表优化的收益，可在独立权重模型上固定 GTP、DP、其他并行配置和优化器，仅切换 `--gtp-shard-vocab`，保持 `--gtp-shard-tied-vocab` 关闭。核对优化侧的输入段和输出段是否分别执行了 `lookup_shard` 和 `local_vocab_cross_entropy`。

## 历史测试结果

测试采用 BF16 和模拟数据，模型为 8 层 GPT，隐藏维度 1024，注意力头数 16，FFN 维度 4096，词表大小 32000。输入和输出权重独立，学习率固定为 `3e-5`。序列长度为 512，微批大小为 1，全局批大小为 8，每步处理 4096 个 token。

各项指标按**无 GTP → 优化 GTP**排列。无 GTP 组使用普通 Adam，优化 GTP 组使用分布式 Adam。结果反映并行布局和优化器共同变化后的整体表现。

| 优化侧 TP/GTP/DP/PP/CP/SP | 无 GTP 侧 DP | 总时间（s）     | 稳态吞吐（tokens/s） | 峰值 allocated（MiB） | 峰值 reserved（MiB） |
| ------------------------- | ------------:| ---------------:| --------------------:| ---------------------:| --------------------:|
| 2/4/1/1/1/0               | 4            | 28.599 → 39.083 | 26,914 → 16,930      | 2,119.08 → 819.96     | 2,210 → 826          |
| 4/2/1/1/1/0               | 2            | 64.819 → 59.236 | 15,114 → 9,071       | 1,183.02 → 763.36     | 1,234 → 770          |
| 4/2/1/1/1/1               | 2            | 62.285 → 64.355 | 13,383 → 8,258       | 1,158.50 → 738.59     | 1,206 → 744          |
| 2/2/2/1/1/0               | 4            | 28.121 → 37.713 | 27,940 → 17,278      | 2,119.08 → 980.98     | 2,210 → 996          |
| 2/2/1/2/1/0               | 2            | 43.791 → 53.586 | 23,562 → 13,817      | 1,209.78 → 789.21     | 1,234 → 802          |
| 2/2/1/1/2/0               | 2            | 51.560 → 71.939 | 10,790 → 7,136       | 2,058.83 → 929.60     | 2,172 → 948          |

六组配置的单卡峰值 allocated 降低了 34.8%～61.3%，稳态吞吐均有下降。以 TP=2、GTP=4 为例，峰值 allocated 降低 61.3%，稳态吞吐为无 GTP 的 62.9%。TP=4、GTP=2、SP=0 组的 100 步总时间较短，主要因为两侧首步分别耗时 37.93 s 和 14.39 s。评估长时间训练速度时应同时查看稳态吞吐。
