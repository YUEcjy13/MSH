# 2026-12-29b C0 执行回复：M1 审计数据 + EnvAsScaffold 摸底

按 `work_order_2026-12-29.md`（P0-1～P0-4）与 `work_order_2026-12-29b.md`（C0-1/C0-3）执行。**未开任何 GPU 训练。**

## 1. C0-1：日志字段确认

`runs/hijack_rl/grpo_m1_biFull_s0.json` 的 `metrics[0]` 完整键名：

```
['step', 'R_scaff', 'R_bare', 'ERR', 'denom_ERR']
```

训练步的键名：

```
['step','loss','R_train','A_err','A_rec','sum_A','grad_norm','q_err']
（评估步额外有 R_scaff/R_bare/ERR/denom_ERR）
```

- **没有 `err_shift` / `rec_shift`**，确认你的修正 1 成立。
- `A_err` / `A_rec` 是**每步一个标量**（post-shift 组内平均），不是每组列表；`sum_A` 是 pre-shift 的轨迹优势之和。
- 代理指标（`A_err` 恰为 0 的步数占比）可直接算，见 §4。

## 2. C0-3：EnvAsScaffold 环境摸底（5 项）

仓库：`third_party/EnvAsScaffold`，commit **`56c26bc2440a0de33d263ec4d01cc3885d688163`**，日期 **2026-09-09**。

### 2.1 N_eval（关键）

| 配置 | SciWorld | BFCL |
|---|---:|---:|
| `scripts/train.sh` 默认（通用入口） | **128** | **400** |
| `scripts/run_sciworld.sh` / `run_bfcl.sh` | 128 | **64** |
| 数据池 | `L0_idx.json` test **1661** | 4 类 × 200 = **800** 条，固定 Val 为每类 idx 100–199，共 **400** |

- `get_bfcl_fixed_split()`：Train = 每类 0–99（400），Val = 每类 100–199（**400**）。
- `sample_balanced_eval_ids` 按 4 类分层均匀采样，`env_num` 由 `data.val_batch_size` 决定。
- README 的 “BFCL/SciWorld 验证任务数 64/128” 对应 `run_*.sh`；`train.sh` 的 BFCL 默认是 **400**。
- 代码实际用 **BFCL v4 multi-turn**（四个 `BFCL_v4_multi_turn_*.json`），论文写的是 v3；引用时需注明“代码为 v4”。

**⇒ 若 C1 用 `train.sh`：BFCL 400 题、SciWorld 128 题，SE 分别约 2.5pp / 4.4pp；3.0pp 在 BFCL 上仍只有 1.2 SE。**

### 2.2 异质反馈开关的确切位置

`agent_system/environments/env_manager.py`：

- **SciWorld Consistent（V7，`sciworld_diversev7`）**：`SciWorldHintV7EnvironmentManager`，**第 365 行**
  ```python
  if i < len(text_obs) // 2:   # 整个 batch 前半给 hint
  ```
  由于 batch 是“prompt × G”排列，前半对应前半数 prompt 的所有 rollout ⇒ **同组内一致**。
- **SciWorld Inconsistent（V8，`sciworld_diversev8`）**：`SciWorldHintV8EnvironmentManager`，**第 570 行**
  ```python
  if i % 2 == 0:   # 偶数 env 给 hint，同一 group 内一半有、一半无
  ```
  这是**确定性交替**，不是概率 0.5。
- **BFCL diverse（`bfcl_diversev3`）**：`agent_system/environments/env_package/bfcl/envs.py` **第 200–205 行**
  ```python
  rng = random.Random(seed)
  if rng.random() > 0.5: is_diverse = True
  is_diverse = is_diverse if self.is_train else False
  ```
  验证时强制关闭提示。

`scripts/train.sh` 第 17–24 行的映射：`enriched→sciworld_diversev7 / bfcl_diversev3`，`inconsistent→sciworld_diversev8`（仅 SciWorld）。

### 2.3 Advantage 注入接口

- 入口：`verl/trainer/ppo/ray_trainer.py` **`compute_advantage` 第 244 行**。
- GRPO 分支：**第 283–296 行**，调用 `core_algos.compute_grpo_outcome_advantage`。
- 实现：`verl/trainer/ppo/core_algos.py` **第 113 行** `compute_grpo_outcome_advantage`，参数 `token_level_rewards / response_mask / index / traj_index`。

**缺口（C0-2 必须处理）**：rollout batch 里**没有** `feedback_injected` 或 per-turn `tool_error`。`agent_system/multi_turn_rollout/rollout_loop.py` 第 431–439 行只落盘 `env_info=[i,step]`、`is_action_valid`、`tool_calling`。要按 turn 标注 err/rec，需要在 env manager 把“本步是否注入 hint”与“本步 tool 是否报错”写进 `infos`，再由 rollout_loop 写进 `batch.non_tensor_batch`。**建议 C0-2 接口按这个方案加。**

### 2.4 单卡可行性

- `train.sh` 默认 **8 GPU**，`train_batch_size=16`、`G=8`（128 rollouts/step），`max_prompt=8192`、`max_response=2048`、`max_steps=15`（SciWorld）/`50`（BFCL），**200 步**。
- 脚本**没有 LoRA 配置**，默认全参数 FSDP；单张 80GB 无法同时容纳 4B 全参数 + vLLM rollout。
- 若改成 LoRA + 缩小 `train_batch_size/G`，单卡显存可行，但 200 步 × 多轮（15/50 步）在单卡上会非常慢；**具体条/GPU·h 需要 C1-1 冒烟实测**，这里不猜。
- SciWorld 依赖：Java 1.8+（本机 `openjdk 1.8.0_302` 满足），`scienceworld.jar` 已在仓库内；BFCL v4 数据已在 `bfcl_eval/data/`，无需额外下载。

## 3. P0-1：M1 完整曲线（step 0/15/30/45/60）

完整 12 run 的逐点表在 `runs/hijack_rl/m1_analysis/P0-1_curves.md`。四臂均值：

| 臂 | 指标 | 0 | 15 | 30 | 45 | 60 |
|---|---|---:|---:|---:|---:|---:|
| Vanilla | R_bare | .430 | .433 | .467 | .463 | .470 |
| | R_scaff | .510 | .517 | .530 | .520 | .543 |
| | ERR | .152 | .158 | .127 | .112 | .147 |
| TACA-AP | R_bare | .430 | .430 | .453 | .460 | .467 |
| | R_scaff | .500 | .513 | .513 | .537 | .537 |
| | ERR | .133 | .157 | .118 | .150 | .142 |
| Bi-RGA Strat | R_bare | .430 | .447 | .457 | .463 | .470 |
| | R_scaff | .500 | .513 | .527 | .533 | .547 |
| | ERR | .133 | .129 | .140 | .138 | .154 |
| Bi-RGA Full | R_bare | .430 | .443 | .453 | .457 | .467 |
| | R_scaff | .510 | .523 | .530 | .533 | .540 |
| | ERR | .152 | .155 | .150 | .149 | .148 |

**曲线从 step 15 起就纠缠**（BiFull 的 R_bare 在 15 步仅比 Vanilla 高 1.0pp，随后被追平），支持“机制从一开始没起作用”，不支持“后期漂移”。

## 4. P0-3：Vanilla 的 `A_err` 原始值（最重要）

- 逐 step 原始值：`runs/hijack_rl/m1_analysis/P0-3_vanilla_Aerr.csv`（3 seed × 60 步）。
- 统计：

| seed | n | `A_err>0` | `A_err=0` | `A_err<0` | 分位（25/50/75） | min / max |
|---|---:|---:|---:|---:|---|---|
| 0 | 60 | **0** | 9 | 51 | −.357 / −.233 / −.123 | −2.268 / **0.000** |
| 1 | 59 | **0** | 12 | 47 | −.379 / −.185 / −.063 | −1.358 / **0.000** |
| 2 | 60 | **1** | 11 | 48 | −.340 / −.190 / −.050 | −.939 / **+.036** |

**39 步里 `A_err>0` 只有 1 步（0.56%）**；其余为负或 0。`A_err=0` 的 32 步里包含“该步无 err turn”与“恰好均值为 0”两类，但**只要 not >0，步骤 2 的 err 侧投影就不会触发**。

**⇒ 步骤 2 的 err 侧几乎全程空转，解释 (a) 被证实。**

**rec 侧同样空转**：Vanilla 的 `A_rec<0` 只有 **4/157 步（2.5%）**（min −.483，其余 ≥0），而投影只在 `<0` 时触发。

**BiFull 的代理**：`A_err=0` 的步数 10–12/60（约 18%），这是“shift 触发或天然为 0”的上界；与 Vanilla 的 0.56% 对比，说明投影**最多**只在少数步起作用。

## 5. P0-2：训练动力学完整序列

完整每 5 步表在 `runs/hijack_rl/m1_analysis/P0-2_dynamics.md`。四臂均值（step 1/15/30/45/60）：

| 臂 | 量 | 1 | 15 | 30 | 45 | 60 |
|---|---|---:|---:|---:|---:|---:|
| Vanilla | A_err | −.450 | −.165 | −.015 | −.241 | −.239 |
| | A_rec | .232 | .411 | .041 | 1.294 | .303 |
| | ΣÃ | 0 | 0 | 0 | 0 | 0 |
| | grad | .914 | 1.675 | 1.687 | 1.558 | .800 |
| | q_err | .287 | .458 | .365 | .380 | .328 |
| BiFull | A_err | −.281 | −.100 | −.028 | −.146 | −.149 |
| | A_rec | .527 | .939 | .159 | 1.032 | 1.037 |
| | ΣÃ | +.225 | −.163 | −.043 | −.128 | +.091 |
| | grad | .933 | 1.655 | 1.932 | 1.355 | 1.430 |
| | q_err | .287 | .458 | .370 | .375 | .344 |

- `q_err` 四臂**几乎逐点相同** ⇒ 分层基线改变的是**优势权重**，不是行为分布。
- `grad_norm` 四臂同量级，没有系统性差异。
- `ΣÃ` 在分层两臂于 −0.19～+0.23 间摆动，Vanilla/TACA 恒为 0。

## 6. P0-4：`R_bare` 的解码方式

**不是贪心**。`scripts/hijack_grpo_mbpp.py` 的 `_generate` 固定：

```python
model.generate(..., do_sample=True, temperature=1.0, top_p=1.0, top_k=50)
```

`R_bare` 与 `R_scaff` 使用**同一 seed**（`args.seed*100 + step`），所以两者共享首轮采样；`R_bare` 只是“首轮门禁失败即判 0、不重试”，`R_scaff` 允许重试。step0 四臂 `R_bare` 相同是因为**初始化相同 + seed 相同**，不是贪心。

**⇒ `dR_bare` 与 `dR_scaff` 不是独立噪声：它们共享首轮样本，做配对比较时要注意；不能把两者当独立重复。**

## 7. 对 §3.2 / §4 的确认

- **接受 C1 门控改为曲线形态**：`σ_Δ(Arm2) / σ_Δ(Arm1) ≥ 1.5` 且 2/2 seed 同向；不做显著性检验。接受“端点 3.0pp 在 400 题上只有 1.2 SE”。
- **接受 STOP 条件**：无形态差异 + 双边空转 + 平均差 >−1.5pp ⇒ 停机。
- **接受顺序调整**：C0-3 先于 C0-2；C0-2 的接口按 §2.3 的“infos → batch.non_tensor_batch”方案写。
- **确认 C1 优先 SciWorld + 200 步**，与 FEEs §5.4 Exp4 对齐；BFCL 作为第二基准。
- **不在裁决/接口确认前开 GPU**。

## 8. 产物

- `runs/hijack_rl/m1_analysis/P0-1_curves.md`（12 run × 5 点）
- `runs/hijack_rl/m1_analysis/P0-2_dynamics.md`（12 run × 每 5 步）
- `runs/hijack_rl/m1_analysis/P0-3_vanilla_Aerr.csv`（逐 step 原始值）
- 本回复：`ducc_review/responses/2026-12-29b_c0_response.md`
