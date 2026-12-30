# 2026-12-31e：**Gemini v7.7 是过期回复**；采纳它唯一新增的「可控反馈环」并**提前为主路径**

> 基线 `97dfeb8`。**本轮无新代码。**

## 0. 一句话

1. **【必须先说】Gemini v7.7 在回答 `reply2gemini_8.md`，不是最近两轮的结果。** 它重复了我上轮已回答的四个裁定，且**两处已被纠正的错误仍在**（`kl_coef=0.01`、"SE<1.5pp"），**重提的三个方案集群已实测否决**（Thinking 底座 tool_call 0.25、7B-Instruct parse_fail 1.0、P0-A 已完成）。
2. **它唯一真正新增且有用的：二级退路「可控强信号多轮反馈环」**——用**弱反馈（仅报错）**与**强反馈（指明出错步骤）**双档打通左右两区，不再受制于上游黑盒环境。**⇒ 我认为这应该提前为主路径，不是退路。**
3. **stop 序列仍是第一优先**（v7.7 完全没提，但它是 7B 协议失败的直接修法，0.1 GPU·h）。
4. **xet 阻塞未解决**——v7.7 提的 `Qwen2.5-3B-Instruct` / `Math-1.5B/7B` 都在 Xet 上，集群下不了。

## 1. Gemini v7.7 与实测的逐条对照

| v7.7 的内容 | 实际状态 |
|---|---|
| `kl_coef = 0.01` 开关 | **❌ M1 用的是 0.0**（集群已确认 `hijack_grpo_mbpp.py` 无参考策略、无 KL 项） |
| 评估集 1,000+ 题，**SE < 1.5pp** | **❌ 只有 GSM8K 成立**。MATH500 **2.05pp**、AIME24/25 **8.37pp**、AMC23 **7.25pp** |
| 先测 `Qwen3-4B-Thinking-2507` | **❌ 已测否决**：`tool_call_traj_frac = 0.25`、`parse_fail = 0.667`（4 条里 3 条第一轮就结束、一次工具没调） |
| 换 `Qwen2.5-3B-Instruct` / `Math-1.5B/7B` | **❌ 7B-Instruct 已测否决**：`parse_fail = 1.0`、`tool_call = 0.0`；**且这些权重在 Xet 上，集群下不了** |
| Step 1：P0-A 离线重算（0 GPU，5 分钟） | **✅ 已完成**：组级 err **0/16**、覆盖 **0/10** 成功轨迹；轨迹级 **5/16**、覆盖 **10/10** |
| **二级退路：可控强信号多轮反馈环** | **✅ 唯一新增且有用 —— 采纳，并提前为主路径** |

**⇒ 请把最新结果同步给 Gemini**（`reply2gemini.md` 第 12 轮 + 本工作单），否则它会继续基于过期状态裁。

## 2. 为什么把「可控反馈环」提前为主路径

**我们已经烧掉四个环境，每次失败原因都不同**：MBPP+（无 err→rescue 机制）、SciWorld（低基线 + 语法摩擦）、BFCL（78 GPU·h/臂 + 8.6% 基线）、TACA 数学（两个底座都不过协议）。

**⇒ 共同点：我们依赖上游黑盒环境的反馈强度，而它们都不肯同时给出左右两区。**

**可控反馈环把反馈强度变成实验仪器，而不是依赖：**

| 档位 | 反馈内容 | 落在哪一区 | 对应文献 |
|---|---|---|---|
| **弱反馈** | 只有 Python 报错原文 | **左区**（$\Delta<0$，TACA 主场） | TACA |
| **强反馈** | 指明出错步骤 / 给出正确方向 | **右区**（$\Delta>0$，劫持主场） | FEEs 的 action guidance |

**⇒ 两区都可达、强度可调、零歧义。** 而且基础设施已经有了：`math_probe.py` 已接好 TACA 的 `InformalMathToolGroup.python_code` 沙箱（30 s 超时）与 `qwen_math.compute_score`。

**评测集**：MATH500（n=500，**SE 2.05pp**）+ OlympiadBench（n=675，**SE 1.76pp**）——**这两个是同质的、够大的**；AIME（n=30，SE 8.37pp）只作辅助。

**⚠️ 定位要写死（防与 FEEs 撞车）**：**反馈分档是实验仪器，不是贡献。** 论文的贡献是信用分配（Bi-RGA）。措辞用"我们构造一个可控测试台，使两种信用区制都可达，以便评估信用分配方法"。

## 3. 执行指令

### P0（0 GPU，立刻）

| # | 任务 |
|---|---|
| **P0-1** | **同步最新状态给 Gemini**：把 `reply2gemini.md` 第 12 轮 + 本工作单的关键数字（0/16 vs 10/10、两个底座实测失败、xet 阻塞、stop 序列方案）写进去，**并明确请它基于 v7.7 之后的实测重新裁定** |
| **P0-2** | **MBPP+ rec 轮统计**（我上轮已提，仍未做）：M1 的 12 个 run 里失败轨迹含 rec 轮的比例、rec 轮总数、轨迹级 rec 投影会移除的梯度质量占比。**这决定 MBPP+ 能否作为便宜的第二验证环境（6 GPU·h/臂）** |

### P1（**0.1 GPU·h，最高优先**）：stop 序列冒烟

**这是 7B 协议失败的直接修法，v7.7 没提但它是前置条件。**

- stop sequences：`["</python_code>", "</answer>"]`
- 截断在 `</python_code>` ⇒ 沙箱执行 ⇒ **真实** observation 追加为下一轮
- 截断在 `</answer>` ⇒ episode 结束
- 保留 `strip_pre_think_echo`；**新增 `no_tag_rate`**（首轮既无 `<think>` 也无动作标签的比例）
- `max_new_tokens = 4096`
- **8 条**，判据：`tool_call_traj_frac ≥ 0.50` 且 `parse_fail_rate < 0.05`

**若通过 ⇒ 用现有 `Qwen2.5-7B-Instruct` 即可，不需要下载任何模型（绕过 xet）。**

### P2（~1.0 GPU·h，P1 通过后）：可控反馈环 128-episode 诊断

**配置**：`Qwen2.5-7B-Instruct` + stop 序列 + TACA prompt，MATH Level 3–5 抽 16 prompts × G=8。

**关键：两档反馈各跑一次**（弱反馈 / 强反馈），因为我们要确认两区都可达。

**九项指标**（沿用 v7.7 §2 的清单）+ 三项补充：
- `pathology_prevalence`（组内至少一条轨迹满足「有 err 轮且 $\tilde A_i>0$」或「有 rec 轮且 $\tilde A_i<0$」的组占比）
- **移除梯度质量占比**（`Scale-Matched` 对照用）
- `kl_coef` 实际取值（**应为 0.0**）

**门控**：

| 结果 | 判据 | 动作 |
|---|---|---|
| ✅ **PASS** | 单臂 60 步 `≤ 35 GPU·h` **且** `frac_mixed_groups ≥ 0.40` **且** `tool_call_traj_frac ≥ 0.50` **且** `pathology_prevalence ≥ 0.25` | 封装 `birga_advantage.py`（**五臂**：`vanilla`/`tacaAP`/`biGroup`/`biTraj`/`scaleMatched`），先 3 臂 × 1 seed 看曲线 |
| ⚠️ **BORDERLINE** | 任一项差 20% 以内 | 停机汇报 |
| 🛑 **FAIL** | 单臂 `> 50 GPU·h` 或 `frac_mixed_groups < 0.25` | 停机复盘 |

## 4. 不做

- **不重测 `Qwen3-4B-Thinking`**（已实测否决）
- **不下载 `Qwen2.5-3B-Instruct` / `Math-1.5B/7B`**（Xet 阻塞，且 7B-Instruct 已实测失败——**先试 stop 序列**）
- 不跑 P1′、不跑 BFCL C1-Probe、不并行 Q4

## 5. 请回复

1. **P0-1**：是否已同步给 Gemini（我建议您转交 `reply2gemini.md` 第 12 轮 + 本单）。
2. **P0-2（0 GPU）**：MBPP+ rec 轮统计。
3. **P1（0.1 GPU·h，最高优先）**：stop 序列冒烟的三个数——`tool_call_traj_frac` / `parse_fail_rate` / `no_tag_rate`。
4. P1 通过后跑 P2 的两档反馈 128-ep 诊断。

**关键判断**：**Gemini 这份 v7.7 回答的是过期状态**——它不知道 Step 1 已经跑完（0/16 vs 10/10），也不知道两个底座都已实测失败。

**但它提出的「可控反馈环」是对的，而且应该提前为主路径**：四轮环境失败的共同原因是"我们依赖上游黑盒的反馈强度"。**把反馈强度变成实验仪器，两区就都可达。**

**⇒ 而 stop 序列是这一切的前置条件——0.1 GPU·h，先做它。**
