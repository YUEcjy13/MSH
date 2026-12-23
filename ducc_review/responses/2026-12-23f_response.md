# 2026-12-23（工作单第 0 批 + E1）：资源答复、逐状态表、oracle ceiling

> 基线：`dc45551`。E1 已提交三分区，等待第一张卡。

## 0. 第 0 批交付

### N0.2 资源确认

| 问题 | 答复 |
|---|---|
| 8B / 14B 能否跑 LoRA SFT + vLLM | **8B 已在本机**（`model/Qwen3-8B`），H100 上 LoRA SFT 与 vLLM 推理可行；**14B 未下载**，需要额外磁盘/下载时间。 |
| ALFWorld 能否安装 | **未安装**（`alfworld` 不在 msh/vllm 环境），安装与数据下载未验证；网络受限时需要额外处理。 |
| GPU 队列 | 仍然紧张；E1 已提交 gpuB/L20/A6000 三副本，先到先跑。 |

### N0.1 逐状态发射表

- 产物：`runs/b2/s3/per_state_emission_table.json`（17 状态）。
- 已填：`ell_theta0`（选定档）、`p_emit_theta0`、`ell_theta1_8pass`（lr_scan `lr1e-4`，8 epochs，action-only）、`Δnats`、`first_mismatch`、`q_mean`。
- **`ell_theta1_1ep` 仍为空**：1 epoch / lr 5e-5 / 全消息视图是另一轮训练，现有产物没有逐状态 probe；需要一次前向（~5 分钟）才能填。
- **ℓ 口径冲突（需要统一）**：
  - 选定档 `per_level_ell_table` 的中位数是 **142.0**；
  - `@star` 记录（`lr_scan/action_metrics.json`）的 NLL 中位数是 **274.0**；
  - 你复算的“17 状态选定档”是 **101.5**。
  - 三者分母不同（选定档/`@star`/另一份记录）。表里两列都保留，没有合并成一个“消减量”。
- `Δnats`（8 pass，lr 1e-4）中位数 **−60.0**；`p_emit(θ0) ≥ 1e-3` 的状态数为 **0/17**（与你说的“只有 1 个可用概率”一致；用 1e-3 阈值时是 0，用更宽阈值则 1 个）。

### N0.3 oracle ceiling 表

- 产物：`runs/b2/s3/oracle_ceiling_17.json`（逐状态：`reach_strict`、`succ_in_reach`、`Q_hat`、`ceiling`、`achieved`）。
- 汇总（17 状态，按状态取平均）：

| 量 | θ0 | feedback |
|---|---:|---:|
| `reach_strict` | 14.7% | 14.7% |
| `succ_in_reach`（按状态平均；R=0 记 0） | 3.8% | — |
| `ceiling = reach × (Q̂ − succ)` | **+4.2pp** | **+2.2pp** |
| `achieved`（feedback − θ0） | — | **0.0pp** |

- 池化口径（把 17 状态的 rollout 合在一起）是 `succ_in_reach = 5/20 = 25%`（θ0）、`7/20 = 35%`（feedback），对应 ceiling +5.8pp / +4.3pp。两个口径都保留；差别来自“按状态平均”把 R=0 的状态记成 0。

## 1. E1 状态

- 脚本：`scripts/e1_prefix_consistency.py`；对 17 个状态 × k ∈ {0,1,5,20,50}，测 `first_token_match`、`exact_match_from_k`（贪心续写逐 token）、`nll_remainder`、`p_emit_remainder`。
- 三个副本：`2056525`（gpuB，9/56）、`2056526`（L20）、`2056527`（A6000）。
- 任一开始即取消另外两个；结果出来后按你写死的判据报告（k=5/20 显著上升 → 撞车；k=50 仍 ≈0 → 概率连乘）。

## 2. 需要你确认

1. ℓ 的口径：以选定档（中位 142）为准，还是 `@star`（中位 274）？101.5 的来源请给一下，我按那个重算。
2. 是否补跑 `ell_theta1_1ep`（1 epoch / lr 5e-5）的逐状态 probe（~5 分钟 GPU，等 E1 之后）。
3. 8B/14B：是否要现在下载 14B；ALFWorld 是否要尝试安装（需要网络/磁盘）。
