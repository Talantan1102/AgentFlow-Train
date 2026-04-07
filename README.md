# AgentFlow-Train

基于 [verl](https://github.com/volcengine/verl) 的 GRPO 训练，使用 AgentFlow 合成数据训练多轮工具调用模型。

## 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| 训练框架 | FSDP2 (PyTorch) | 分布式训练，verl 原生支持 |
| 推理后端 | sglang | Rollout 生成，RadixAttention 加速多轮共享 prefix |
| 参数高效 | LoRA | 只训练低秩适配层，显存开销大幅降低 |
| RL 算法 | GRPO | 无需 Critic 模型，组内相对排序 |
| 奖励函数 | AgentFlowReward | Sandbox 重放工具调用 + 多维度评分 |

## 架构

```
AgentFlow (数据合成 + Reward)     AgentFlow-Train (训练)
┌───────────────────────────┐    ┌──────────────────────────┐
│ synthesis/ → 轨迹 + QA     │    │ verl/  (git clone)        │
│ training/reward/ → 奖励模块│◄───│ reward_fn.py → 适配层     │
│ sandbox/ → 工具执行环境     │    │ data_preprocess.py        │
└───────────────────────────┘    │ scripts/run_*.sh          │
                                 └──────────────────────────┘
```

核心思路：**不造轮子**。训练代码完全使用 verl 官方实现，只写两个薄层：
- `reward_fn.py`：将 AgentFlow 的 sandbox-based reward 适配为 verl 的 `compute_score` 接口
- `data_preprocess.py`：将 AgentFlow 合成数据转为 verl 的 parquet 格式

## 快速开始

### 1. 环境安装

```bash
# Clone verl（已完成）
git clone https://github.com/volcengine/verl.git

# 一键安装
bash scripts/setup_env.sh
```

### 2. 数据准备

```bash
# 将 AgentFlow 的合成数据转为 verl parquet 格式
python data_preprocess.py \
    --qa_file ../AgentFlow/results/synthesized_qa.jsonl \
    --traj_file ../AgentFlow/results/trajectories.jsonl \
    --output_dir data/
```

### 3. 启动 Sandbox（Reward 需要）

```bash
cd ../AgentFlow
./start_sandbox_server.sh --config configs/sandbox-server/finance_research_config.json
```

### 4. 开始训练

```bash
# Qwen3-8B + LoRA（8x GPU）
bash scripts/run_qwen3_8b_agentflow.sh

# Qwen3-30B-A3B MoE + LoRA（8x H20/A100）
bash scripts/run_qwen3moe_30b_agentflow.sh
```

## 训练脚本说明

| 脚本 | 模型 | 硬件 | 训练 | 推理 |
|------|------|------|------|------|
| `run_qwen3_8b_agentflow.sh` | Qwen3-8B | 8x GPU | FSDP2 + LoRA | sglang (TP=2) |
| `run_qwen3moe_30b_agentflow.sh` | Qwen3-30B-A3B | 8x H20/A100 | FSDP2 + LoRA + offload | sglang (TP=4) |

两个脚本都基于 verl 官方 example 改写，主要改动：
- `actor_rollout_ref.rollout.name=sglang`（推理后端改为 sglang）
- `actor_rollout_ref.model.lora_rank` / `lora_alpha` / `target_modules`（启用 LoRA）
- `actor_rollout_ref.actor.strategy=fsdp2`（使用 PyTorch FSDP2）
- `reward.custom_reward_function.path` 指向 `reward_fn.py`

### LoRA 配置

默认 `rank=32, alpha=64, target_modules=all-linear`，可通过环境变量覆盖：

```bash
LORA_RANK=64 LORA_ALPHA=128 bash scripts/run_qwen3_8b_agentflow.sh
```

训练完成后 LoRA 权重会自动合并到基础模型（`+actor_rollout_ref.model.lora.merge=True`）。

### 显存开销对比

以 Qwen3-8B 为例（单卡估算）：

| 方案 | 显存 |
|------|------|
| Full fine-tune | ~60 GB |
| LoRA (rank=32) | ~20 GB |
| LoRA + param_offload | ~12 GB |

30B MoE 模型脚本默认开启 `param_offload=True` + `optimizer_offload=True`。

## Reward 适配

verl 的 reward 接口签名：

```python
def compute_score(
    data_source: str,       # "agentflow"
    solution_str: str,      # 模型生成的回答
    ground_truth: str,      # 期望答案
    extra_info: dict,       # 包含 tags、question 等
    **kwargs,
) -> dict:                  # {"score": 0.85, ...}
```

`reward_fn.py` 将此接口映射到 `AgentFlowReward`，后者在 sandbox 中重放工具调用并计算多维度奖励。

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `AGENTFLOW_ROOT` | `../AgentFlow` | AgentFlow 项目根目录 |
| `SANDBOX_SERVER_URL` | `http://127.0.0.1:18890` | Sandbox 服务地址 |
| `RESOURCE_TYPES` | `unified_finance` | Sandbox 资源类型 |
| `REWARD_MAX_TURNS` | `15` | Reward 重放最大轮次 |
| `LORA_RANK` | `32` | LoRA 秩 |
| `LORA_ALPHA` | `64` | LoRA alpha |
| `NGPUS` | `8` | 每节点 GPU 数 |
| `NNODES` | `1` | 节点数 |

## 自定义训练配置

所有 verl 参数都可以通过命令行尾部追加覆盖：

```bash
# 减小 batch size
bash scripts/run_qwen3_8b_agentflow.sh data.train_batch_size=64

# 调整 GRPO group size
bash scripts/run_qwen3_8b_agentflow.sh actor_rollout_ref.rollout.n=8

# 切回 vllm 推理后端
bash scripts/run_qwen3_8b_agentflow.sh actor_rollout_ref.rollout.name=vllm

# 启用 wandb
bash scripts/run_qwen3_8b_agentflow.sh trainer.logger='["console","wandb"]'
```

完整参数参考 verl 官方文档。
