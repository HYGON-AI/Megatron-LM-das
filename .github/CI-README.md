# Megatron-LM-das CI 说明

CI 划分为两条独立流水线：PR 只执行单元测试，Nightly 只执行定时或手动发起的真实
训练验证。两条流水线都使用由仓库变量指定的 HCU 训练镜像。

## 流水线

| Workflow | 触发 | 测试范围 |
|---|---|---|
| `PR Test (HCU)` | `pull_request_target`、手动触发 | 完整 `tests/unit_tests` |
| `Nightly Test (HCU)` | 每天 19:00 UTC（北京时间次日 03:00）、手动触发 | Qwen3-8B pretrain 10 steps、Qwen3-8B SFT 10 steps、Qwen3-VL-8B SFT 10 steps |

Nightly 的手动入口支持 `all`、`pretrain`、`sft`、`vl_sft`。选择 `all` 时，三个训练
用例按 pretrain、SFT、VL SFT 的顺序串行运行，每个训练 job 使用一台 8 卡 runner。
测试和属主恢复 job 从组织 `ci-general` 组申请标签为 `[self-hosted, ci, bw1100]` 的 runner，
不保证不同 job 分配到同一台机器。即使前一阶段失败，属主恢复 job 成功后仍会继续运行后续阶段，最终由
`Finish` 汇总三项结论。

## Qwen3-8B 训练入口

Nightly 维护 CI 专用副本 `tests/bw1100/nightly/train_qwen3_8B.sh`（复制自
`examples/qwen3/train_qwen3_8B.sh`，便于追加 nightly 专属参数而不改动共享
example），通过 `tests/bw1100/nightly/run_qwen3.sh` 启动：以 **mpirun**（example
的默认后端）拉起 8 个 rank，source `requirements/env.sh` 提供
`CUDA_DEVICE_MAX_CONNECTIONS=1` 等训练必需环境，并把数据集索引缓存重定向到
容器可写目录（资产挂载只读）。
该脚本接受以下环境变量：

| 变量 | Nightly 值 | 说明 |
|---|---|---|
| `TRAINING_MODE` | `pretrain` / `sft` | 选择 indexed dataset 或 SFT JSONL 参数 |
| `TRAIN_ITERS` | `10` | 训练步数 |
| `DATA_PATH` | 仓库变量注入 | pretrain dataset prefix 或 SFT 目录 |
| `TOKENIZER_MODEL_PATH` | 仓库变量注入 | Qwen3-8B Hugging Face 模型目录 |

example 通过 Megatron Bridge 加载 Hugging Face 权重；pretrain 使用 `.bin/.idx`
dataset prefix，SFT 使用目录下的 `train.jsonl` 和 `valid.jsonl`。资产路径必须
位于 `DAS_HCU_ASSET_ROOT` 之下（workflow 校验）。

两个 run 脚本都在 source `requirements/env.sh` 之后重新导出 `MEGATRON_PATH`：
env.sh 用 `$0` 推算该变量，被别的脚本 source 时会算成 `/`。它应当指向 **本仓库
根**——训练入口 `pretrain_gpt.py` / `pretrain_vlm.py` 的仓库版本才注册了本仓库的扩展
参数（`--vlm-data-config-path`、`--model-arch` 等），`3rdparty/Megatron-LM` 下的
上游同名文件没有。

## Qwen3-VL-8B SFT 入口

`tests/bw1100/nightly/train_qwen3vl_8B.sh` 同样是 `examples/qwen3/train_qwen3vl_8B.sh`
的 CI 副本（把写死的 `TRAIN_ITERS` 改为可由环境注入），由
`tests/bw1100/nightly/run_qwen3vl.sh` 以 **torchrun** 拉起 8 个 rank。torchrun 不提供
`OMPI_COMM_WORLD_*`，因此包装脚本显式导出 `NODE_RANK`/`NNODES`/`GPUS_PER_NODE`。

`DATA_PATH` 指向 `vlm-config.json`（VL 数据集描述文件，其中的 `path` 必须是可读的
`train.jsonl` / `valid.jsonl` 绝对路径，且 jsonl 内的图片路径也需可解析）。

## 仓库变量

在 Settings → Secrets and variables → Actions → Variables 中配置：

| 变量 | PR | Nightly | 说明 |
|---|---|---|---|
| `DAS_HCU_CI_IMAGE` | 必填 | 必填 | 训练镜像滚动 tag，形如 `<harbor>/megatron:0.18.2-latest` |
| `DAS_HCU_ASSET_ROOT` | - | 必填 | 模型和数据共同根目录，只读挂载 |
| `DAS_QWEN3_8B_MODEL_PATH` | - | 必填 | Qwen3-8B Hugging Face 模型绝对路径 |
| `DAS_QWEN3_PRETRAIN_DATA_PATH` | - | pretrain 必填 | Megatron indexed dataset 绝对前缀 |
| `DAS_QWEN3_SFT_DATA_PATH` | - | SFT 必填 | 含 `train.jsonl`、`valid.jsonl` 的绝对目录 |
| `DAS_QWEN3VL_8B_MODEL_PATH` | - | VL SFT 必填 | Qwen3-VL-8B Hugging Face 模型绝对路径 |
| `DAS_QWEN3VL_SFT_DATA_PATH` | - | VL SFT 必填 | 含 `vlm-config.json` 的绝对目录 |
| `DAS_HCU_MEGATRON_WHEEL` | 可选 | 可选 | hcu-megatron wheel 路径或 URL |

模型与数据路径必须位于 `DAS_HCU_ASSET_ROOT` 下。资产根以只读 volume 挂载，训练
日志、TensorBoard 与临时文件写入 CI 自有目录，不写回模型或数据目录。

## 依赖与子模块

PR 单测、Nightly pretrain、Nightly SFT 各自在容器中执行：

```bash
python3 -m pip install -r requirements/requirements.txt
```

随后 `tests/bw1100/ci/prepare_workspace.sh` 初始化并核对固定的 Megatron-LM、Energon、
Bridge 子模块，再设置 `PYTHONPATH`。PR 将 `BUCKET=tests/unit_tests` 传给现有
`tests/unit_tests/run_ci_test.sh`，因此该目录新增的测试会自动纳入。

## 安全模型

1. PR 使用 `pull_request_target`，workflow 控制逻辑来自目标分支；checkout 显式使用
   PR head repository 与 head SHA。
2. PR 的控制面 job 运行在 GitHub-hosted runner；测试和属主恢复使用组织 `ci-general`
   组中带 `[self-hosted, ci, bw1100]` 标签的 runner，不再依赖 `DAS_HCU_CI_RUNNER_LABEL`。
3. workflow 权限为只读，不向 PR 测试注入仓库 secrets。
4. Nightly 只运行目标分支代码，不接受 PR head，并使用只读真实资产。
5. 属主恢复是独立 job，只处理其被分配节点上的工作区；多节点池不保证它与测试 job
   同机，因此当前流程不能保证修复测试节点上残留的属主问题。

## 镜像

`.github/workflows/docker-image.yml` 负责构建并推送训练镜像，每次构建同时推送带时间戳
的 tag 和滚动 tag `0.18.2-latest`（实际为 `<harbor>/megatron:latest`）。

构建工作流会在 `docker build` 前从 `NHC_REPO` Variable 读取 `run_nhc` 私有仓库地址，
并使用组织级 Secret `GITLAB_TOKEN` 拉取到 `.ci/run_nhc`，checkout 后删除 `.git`。
`docker/Dockerfile` 只 `COPY .ci/run_nhc` 并执行 `scripts/build_run_nhc.sh` 编译，不再
在构建阶段访问私有仓库，也不接收 run_nhc 地址、commit 或令牌 build-arg。构建结束后
workflow 会清理 `.ci/run_nhc`。若组织级配置未共享到本仓库，需要在仓库设置中配置同名
Variable / Secret。

本仓库不配 schedule：GitHub 对 schedule 是 best-effort（实测会推迟 4.5–6.5 小时），夜间
构建改由 ciimage 仓（内网 GitLab）的定时流水线在每天 00:00（北京时间）调
`workflow_dispatch` 触发，见 ciimage 仓的 `ci/trigger_megatron_nightly_image.yml`。临时补
构建直接在本仓库 Actions 里点 Run workflow。

### 超节点（sf_b075）镜像

构建 job 结束前会把本次镜像的完整 tag 归档成 artifact（`image-tag-megatron` / `tag.txt`）。
ciimage 的定时流水线等本 workflow 的 `build` job 成功后取该 tag，执行
`ciimage convert sf_b075 <tag>` 在训练镜像上叠加 shca 驱动 / UCX / OpenMPI / RCCL，转出
`megatron:<版本>-<OS>-dtk<线>-py<py>-sf_b075-<时间戳>`，推送后登记 DashHub 镜像记录，并另推
短形式别名 `megatron:<版本>-sf_b075-latest`（随最近一次推送变化，结果上报请引用带时间戳的
完整 tag）。

artifact 名、文件名 `tag.txt`、job 名 `build` 是跨仓约定，改名时要同步改 ciimage 仓的
`ci/convert_megatron_nightly.yml`。

测试 workflow 通过仓库变量 `DAS_HCU_CI_IMAGE` 消费该滚动 tag，不再需要在每次构建后手工
更新 digest。超节点机型把 `DAS_HCU_CI_IMAGE` 指到对应的 `<版本>-sf_b075-latest` 或带时间戳的
sf_b075 tag 即可。

HCU runner 主机上有一个每天 01:30 触发的 systemd user timer
(`docker-pull-megatron.timer`)，负责把滚动 tag 拉到本地，并只保留最近 3 个构建以控制磁盘
占用。构建 workflow 在 00:40 前后完成推送（定时由 ciimage 流水线在 00:00 触发），因此拉取时
取到的即为当日镜像。

若需临时回退到某个历史构建，把 `DAS_HCU_CI_IMAGE` 改成对应的时间戳 tag 即可。
