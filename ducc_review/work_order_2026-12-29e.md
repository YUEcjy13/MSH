# 2026-12-29e（C1-Diag FAIL 复核）：**我又错了一处**；模型也不对（FEEs 用 `Qwen3-4B-Thinking-2507`）；已修并推

> 基线 `d6ae6ab`。**本轮推送：`hijack_grpo_sciworld.py`（三个合法性信号分离）+ 2 个新单测（83 passed）。**
> **⚠️ 本工作单开头又是一次撤回：我上轮 §2.2 的"合法性判定改为读官方结果"改错了。**

---

## 0. 我上轮 §2.2 改错了（撤回）

我上轮把合法性改成：

```python
valid = official_valid and available     # is_action_valid AND action_available
```

**这是错的。** 读上游代码后：

| 信号 | 上游怎么用 | 结论 |
|---|---|---|
| `info["is_action_valid"]` | `ray_trainer.py:213-217`：只驱动**软惩罚** `reward -= invalid_action_penalty_coef * (1 - valids)`，系数 **0.1**（`ppo_trainer.yaml:59`、`run_sciworld.sh:63`） | **不是门控，是软惩罚** |
| `info["action_available"]` | **除 `projection.py` 外从未被读取** | **死信号** |

**⇒ 我把一个软惩罚信号和一个死信号相与，得到一个比上游严得多的判据。** 非 thinking 模型没有 `<think>` ⇒ `is_action_valid` 恒 0 ⇒ 我的 `q_err` 恒 1.0，**即使动作本身完全正确**。

### 0.1 正确的 err/rec 信号是**环境自己的拒绝**

ScienceWorld 对未知动作的回应是 **`"No known action matches that input."`**（FEEs 的 MC 模板里明确写了这句话表示动作非法）。

**⇒ `role` 赋值与 `q_err` 应基于 `env_rejected`（观测里出现这句话），而不是 `is_action_valid`。**

### 0.2 已修：三个信号彻底分离，永不再合并

| 字段 | 含义 | 用途 |
|---|---|---|
| `env_rejected_rate` | 环境拒绝了该动作 | **驱动 `err`/`rec` 角色与 `q_err`（唯一正确的语义）** |
| `format_bad_rate` | `is_action_valid == 0`（缺 `<think>`/`<action>`/含中文） | **独立诊断**（对应上游 0.1 软惩罚） |
| `unavailable_rate` | 动作不在 `possible_actions` 里 | **独立诊断**（上游死信号） |
| `parse_fail_rate` | 回复里根本没有 `<action>` 标签 | **截断的直接指标** |

**单测 `test_reject_regex_matches_scienceworld_refusal` + `test_three_validity_signals_are_distinct_fields` 钉住。**

---

## 1. 模型也不对：FEEs 用的是 `Qwen3-4B-Thinking-2507`

集群从 `Qwen3-4B-Instruct-2507`（non-thinking）换成了 **`Qwen/Qwen3-4B`**。**换对了方向，但换错了型号。**

FEEs 论文 §Implementation（原文）：

> Training is conducted with **Qwen3-4B-Thinking-2507** using GRPO for 200 steps across the four enriched environments. Each training step utilizes **16 parallel environments** with a 15-interaction rollout length and a **1 × 10⁻⁶ learning rate**. The task success rate is evaluated on the standard environment **every 5 training steps**, using a strictly disjoint set of tasks.

| | 集群现在 | **FEEs 实际** |
|---|---|---|
| 模型 | `Qwen/Qwen3-4B`（原始 Qwen3-4B） | **`Qwen3-4B-Thinking-2507`** |
| 并行环境 | 4 | **16** |
| lr | 2e-6 | **1e-6** |
| 评估间隔 | 10 步 | **每 5 步** |
| 训练步数 | 60（探针） | 200 |

**⇒ `Qwen/Qwen3-4B` 与 `Qwen3-4B-Thinking-2507` 不是同一个权重。** 2507 版是后续更新的 thinking 变体，**已知更简洁**。

**关键反证**：FEEs 报告 **Qwen3-4B 在 SciWorld 上初始平均分 23.58%**（训练后 47.81%）。
**⇒ 模型能做出合法动作。我们 `parse_fail_rate = 1.0` 是配置问题，不是能力问题。**

---

## 2. 剩下的真问题：CoT 超出 2048

集群的原始输出：

```
<think>
Okay, let's see. The task is to determine if the round seed shape is a dominant or
recessive trait in the unknown E plant. ... (持续 2048 token，仍在 think 内，未出现 <action>)
```

**⇒ `<think>` 开了但 2048 token 内没闭合 ⇒ `<action>` 被截断 ⇒ 兜底取尾部 20 字符 ⇒ 必然非法。**

**这与 `max_new=256` 是同一个失效模式，只是把预算从 256 提到 2048 后仍不够。**

### 2.1 处理顺序（严格按此，不要跳）

| # | 动作 | 成本 | 理由 |
|---|---|---|---|
| **1** | **下载 `Qwen3-4B-Thinking-2507`** 并用它重跑 C1-Diag | ~8 GB | **唯一能消除偏差的选项。** FEEs 用它 + 2048 拿到了 23.58%，说明它的 CoT 在 2048 内能收尾 |
| **2** | 若仍超：**`--max-new 4096`**，并在报告里写明这是与 FEEs 的**唯一偏差** | 0 | 响应预算是资源参数，不是算法选择；**两臂用同一预算即不影响对比有效性** |
| **3** | **不要**在 prompt 末尾加"请在 512 token 内完成推理" | — | **改 prompt 会偏离 FEEs 设定**，且改的是两臂共用的部分，等于换了个任务 |

**⚠️ 不要直接跳到 2。** 先换模型——若 `Qwen3-4B-Thinking-2507` 的 CoT 在 2048 内能收尾，我们就能**零偏差**复现。

---

## 3. 【重要】单卡可行性：无法照抄 FEEs 配置

FEEs 用 **8 GPU + vLLM rollout**（`train.sh` 默认 8 卡、全参数 FSDP）。我们单卡 HF generate：

| 配置 | 每步生成 token | 估算/步 | 60 步 |
|---|---:|---:|---:|
| FEEs（16 env × G8 × 15 turn × 2048） | 3.9 M | 1–2 h | **60–120 GPU·h ❌** |
| 我们 4 env × G8 × 15 × 2048 | 0.98 M | 15–30 min | **15–30 GPU·h** |
| 我们 4 env × G8 × 15 × **4096** | 1.97 M | 30–60 min | **30–60 GPU·h** |

**⇒ 必须在 C1-Diag 里实测单条 episode 耗时，再定 C1-Probe 的规模。**

**两条路**：
- **A（保真）**：接 vLLM 做 rollout（集群 `envs/vllm` 已有）。**收益最大**——单卡 vLLM 生成比 HF generate 快一个量级。代价是要做 LoRA 权重同步，工程量中等。
- **B（缩小）**：`prompts_per_step=4`、`--max-new 2048`、**lr 对齐 1e-6**、**每 5 步评估**。**必须写明与 FEEs 的偏差**（并行环境 16→4）。

**我倾向先 B（把病灶跑出来），确认病灶存在后再评估是否值得为保真上 A。**
**理由**：Pathology-First 的第一步是"病灶在不在"，不是"严格复现"。但**若 4 env 下病灶不出现，我们无法区分"没有病灶"与"规模不够"**——这是 B 的真实风险，必须在报告里写明。

---

## 4. C1-Diag（重跑，≈0.2–0.5 GPU·h）

**先 `git pull` 拿本轮修复。**

```bash
python -m scripts.hijack_grpo_sciworld \
  --model $MSH/model/Qwen3-4B-Thinking-2507 \
  --env-name sciworld_diversev8 --steps 1 --prompts-per-step 4 --g 8 \
  --max-steps 15 --eval-every 1 --eval-n 20 --max-new 2048 \
  --out runs/hijack_rl/sci_c1diag2.json --smoke
```

**必须报的数**（字段已全部落盘）：

| # | 字段 | 判据 |
|---|---|---|
| 1 | `parse_fail_rate` | **< 0.15**（截断的直接指标） |
| 2 | **`env_rejected_rate`** | **< 0.50**（真正的非法动作率） |
| 3 | `format_bad_rate` | 独立看；高说明缺 `<think>`/`<action>` |
| 4 | `unavailable_rate` | 独立看 |
| 5 | `hint_turn_frac` | **> 0 且 ∈ [0.05, 0.30]**（V8 只在 episode 0–3 步注入） |
| 6 | `frac_degenerate_groups` | **< 0.5** |
| 7 | `eval_R` | 记录绝对值（FEEs 报 23.58%，可作参照） |
| 8 | **单条 episode 耗时 + 峰值显存** | **决定 C1-Probe 规模（§3）** |

**外加**：`MSH_DEBUG_TEXT=1` 打印一条**完整 prompt** + 一条**完整原始输出**（确认 `<action>` 有没有被截断）。

### 门控

- ✅ **PASS**（1、2、5、6 同时满足）⇒ 进 C1-Probe
- 🛑 **FAIL**（`parse_fail_rate ≥ 0.15` 或 `env_rejected_rate ≥ 0.50`）⇒ 停机汇报，**按 §2.1 走第 2 步（`--max-new 4096`）**，不要开训练

---

## 5. C1-Probe（PASS 后）

**对齐 FEEs 的部分**：`Qwen3-4B-Thinking-2507`、**lr 1e-6**、**每 5 步评估**、128 题贪心评估。
**偏离 FEEs 的部分（必须写进报告）**：并行环境 16→4。

| 项 | 值 |
|---|---|
| 臂 | `Arm 1 = V7 Consistent` / `Arm 2 = V8 Inconsistent` |
| 步数 | 60（先探路） |
| seed | 0（确认病灶再补 1、2） |
| `prompts_per_step` | 4 |
| `G` | 8 |
| `--max-new` | 2048（若 C1-Diag 需要则 4096，两臂一致） |

**额外必报**：`A_hint` vs `A_no_hint`（基线污染幅度）、`frac_degenerate_groups`（确认没崩）、`global_step_count`（hint 在第 100 步换挡，60 步内不换）。

**病灶门控（沿用 Gemini v7.2 §C1-Probe）**：
- **(a) 震荡**：$\sigma_\Delta(\text{Arm2})/\sigma_\Delta(\text{Arm1}) \ge 1.5$ 且 seed 同向；
- **(b) 信用**：`A_err > +0.10` 或 `A_rec < −0.15`，触发步数占比 ≥30%；
- **(c) 性能**：平均差 ≤ −3.0pp 且 ≥70% 评估点同向。

**⚠️ 若 4 env 下三项全不成立，**不能直接判"没有病灶"——**必须先排除"规模不够"**（§3 的 B 路线风险）。

---

## 6. 我已做 / 不做

**已做并推送**：
- 三个合法性信号彻底分离（`env_rejected` / `format_bad` / `unavailable` / `parse_fail`），`role` 与 `q_err` 改用 `env_rejected`；
- 2 个新单测，**`tests/` 83 passed, 1 skipped**。

**不做**：`birga_advantage.py` 仍不写——等 C1-Diag PASS、确认 `has_hint` 机制正常生效后再写。

---

## 7. 请集群回复

1. **`Qwen3-4B-Thinking-2507` 能否下载**（HF 镜像或代理）；若不能，说明原因，我给替代方案；
2. **C1-Diag 的 8 个数 + 完整 prompt + 完整原始输出**（最高优先）；
3. **单条 episode 耗时**（决定 C1-Probe 走 §3 的 A 还是 B）；
4. 若 FAIL，按 §2.1 第 2 步用 `--max-new 4096` 重跑，**不要改 prompt**。

**关键判断**：这一轮我们连续抓出**三处与上游不一致的常量/型号**——`max_new`（256 vs 2048）、模型（Instruct vs Thinking vs **Thinking-2507**）、合法性判据（我上轮改错的 `is_action_valid AND action_available`）。

**"复现别人的病灶"这项工作，本质是逐行核对每一个与上游的差异。** 这三处任何一处都能让整个实验静默失效，而它们**都不会报错**——只会给出一个看起来"合理"的 null。

**因此我建议：后续每一步都对照 `third_party/EnvAsScaffold` 的实际代码与 `scripts/train.sh` 逐项核对，而不是对照论文正文。** 论文写"概率 0.5 随机注入"，代码是确定性 `i % 2 == 0`；论文写 v3，代码是 v4——**论文正文已经不可靠了，代码才是基准。**
