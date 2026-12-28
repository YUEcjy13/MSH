# 2026-12-29b（执行 Gemini v7.1 · Phase C）：**C1 门控有 4 处会重蹈 M1 覆辙，逐一修正**

> 基线 `96363c9`。**本轮推送：没有新代码**（C0-2 的模块要等 C0-3 的接口确认后才写，见 §4）。
> 依据：`gemini2agent.md` v7.1。**我采纳 Pathology-First 转向与 C0→C1→C2 的顺序，但 C1 的门控与配置有 4 处必须先修。**

---

## 0. 一句话

1. **Gemini 补上了我漏掉的一侧，我认账**：不只是 `mean A_err = −0.257 ≤ 0`，**`mean A_rec = +0.507 ≥ 0` 也已满足** ⇒ **步骤 2 的双边投影在 MBPP+ 上左右两侧同时空转**。我上一轮只诊断了 err 侧。**这个纠正成立，且它让"机制前提不成立"这个结论更硬。**
2. **采纳 Pathology-First**：否决候选 A/C/D，切到 `third_party/EnvAsScaffold`（FEEs 官方）复现已发表病灶。**我核实了这个前提**——FEEs 确实用 **SciWorld + BFCL-v3 Multi-Turn**（§1、§4、Table 1）。
3. **【修正 1】C0-1 做不到**：**日志里根本没有 `err_shift` / `rec_shift` 字段**。`rec` 只落盘 `step/loss/R_train/A_err/A_rec/sum_A/grad_norm/q_err`。**"读 json 统计 shift≠0 的组占比"无法执行。**
4. **【修正 2·致命】C1 的 GO 门控 (a) 重蹈 M1 覆辙**："波动方差显著更大"在 **2 seeds 下不可测**；"掉点 ≥3.0pp"在 BFCL 400 题上 **SE≈2.5pp ⇒ 3.0pp = 1.2 SE，不显著**。
5. **【修正 3】C1 配置与已发表设置不一致**：FEEs §5.4 Exp4 是 **SciWorld + GRPO + Qwen3-4B + 200 步**；Gemini 的 C1 是 **100 步 + BFCL 优先**。**复现已发表病灶必须先对齐原设置**，否则"复现不出来"会被误读成"病灶不存在"。
6. **【修正 4】预算仍低估 2–3 倍**：C1 = 4 run × (6400 训练 + 4000 评估) = **41,600 条**。MBPP+ 实测 H100 3600 条/GPU·h，但 **BFCL/SciWorld 是多轮长程（可达 15 步），单条 rollout 慢得多** ⇒ 预期 **12–25 GPU·h**，不是 6–8。

---

## 1. 我核实的事实（不是照单全收）

### 1.1 成立 ✅

| Gemini 的说法 | 我的核实 |
|---|---|
| FEEs 用 SciWorld + BFCL-v3 Multi-Turn | **✅** 摘要、§1、§4 一致："environments from two widely adopted benchmarks: SciWorld and BFCL"；§4 明确 "BFCL-v3 Multi-Turn" |
| §5.4 Fig.6 证明组内异质反馈导致震荡 | **✅** Res 4 原文："consistent intra-group feedback exhibits a steady increase … In contrast, providing diverse feedback within a single group leads to severe instability, characterized by erratic performance fluctuations with sharp plunges and sudden spikes"；机制归因 "advantages are estimated within each sampling group … distort advantage estimation" |
| 异质反馈 = 0.5 概率随机注入 | **✅** Exp 4："feedback enrichment is typically injected with a probability of 0.5 during training" |
| `Miss Param` 掉 7pp / `Miss Func` 掉 4pp | **✅ 数字属实**：Qwen3-4B+DAPO `Miss Param` **41.00% → 34.00%**、`Miss Func` **52.00% → 48.00%** |

### 1.2 必须澄清的两点 ⚠️

**① Fig.6 的实验是 SciWorld，不是 BFCL。**
原文："we conduct this experiment by training Qwen3-4B **on SciWorld** with GRPO for **200 training steps**"。
**⇒ 要复现这条已发表病灶，第一优先应是 SciWorld + 200 步，不是 BFCL + 100 步。**

**② "Miss Param / Miss Func 掉 4–7pp" 是另一条病灶，与组内一致性无关。**
那组数字是 **"FEEs 训练 vs 标准训练"** 的对比（Table 1），即**脚手架依赖**：FEEs 训练后模型在"没有可用工具"的任务上退化。
**⇒ 这是两条不同的病灶，别混为一谈：**

| 病灶 | 位置 | 现象 | 与我们的关系 |
|---|---|---|---|
| **组内异质反馈 → 训练震荡** | §5.4 Fig.6（SciWorld, 200 步） | 曲线剧烈震荡 | `Bi-RGA` 步骤 1（分层基线）针对它 |
| **脚手架依赖** | Table 1（BFCL） | `Miss Param` 41→34、`Miss Func` 52→48 | **更接近我们最初"功劳劫持"的方向**，但 `Bi-RGA` 不针对它 |

**⇒ C1 复现的是第一条。第二条可以作为后续的独立观察目标，但不要在 C1 报告里混报。**

### 1.3 未能核实的（**请集群从代码里查，不要采信**）

- **"BFCL v3 Multi-Turn 400+ 评估环境"** —— 我在论文里没找到明确数字。**400 究竟是环境数还是题目数、评估集到底多大，必须从 `third_party/EnvAsScaffold` 的代码/配置里读出来。**
  **这个数字直接决定 C1 的 SE 与门控阈值，不能靠估。**

---

## 2. C0-2 的三处修复：我审过，但有一处要提醒

### 2.1 零和去均值（修 `ΣÃ = −0.145`）

```python
A_strat = [(R[i] - base[i]) / (sd + eps) for i]
mean_strat = sum(A_strat) / len(A_strat)
A_strat = [a - mean_strat for a in A_strat]
```

**数学正确（Σ=0）。** 但两点必须注意：

- **这是一个不同的方法。** `Zero-Sum Bi-RGA ≠ 原 Bi-RGA`，**M1 的 null 不能外推**。
- **去均值不只是平移**：部分优势的**符号会跨零**，因此梯度方向会变，不只是整体下移 0.145。**所以它既可能修好问题，也可能引入新问题——这正是要在 C2 里验证的。**

### 2.2 Token-mean 分母（修偏差 A）✅

**必须改。** 这是我在 `work_order_2026-12-29.md` §1.2 标的偏差 A：现在除以 `mask.abs().sum()`，应改为**有效生成 token 总数**。

### 2.3 连续报错链角色标注 ✅（规则正确，但需明确判定依据）

```
若当前轮 t 自身触发报错/拦截         ⇒ role = "err"
否则若 t-1 为 err 且 t 成功通过门禁  ⇒ role = "rec"
其余                                  ⇒ role = "norm"
```

**规则正确**（当前实现没有区分"连续错轮"）。但**必须写死"成功通过门禁"的判定依据**：
- 在 SciWorld / BFCL 里，"通过"是**工具调用返回非错误**，还是**任务进度推进**？两者不同。
- **判定依据不同会改变 `rec` 集合，进而改变投影的作用范围。**

---

## 3. C1 门控的修正（**这是本轮最重要的部分**）

### 3.1 原门控的两个问题

**问题 A："曲线波动方差显著更大"在 2 seeds 下不可测。**
2 个 seed 给每个时间点 2 个数，**无法做方差显著性检验**。

**问题 B："掉点 ≥3.0pp" 仍低于显著性。**

| 评估集 | SE（二值，p≈0.5） | 3.0pp 相当于 | 显著所需 |
|---:|---:|---:|---:|
| MBPP+ 100 题 | 5.00pp | 0.60 SE | 9.8pp |
| BFCL 400 题（**待核实**） | 2.50pp | **1.20 SE** | **4.9pp** |
| BFCL 800 题（若实际如此） | 1.77pp | 1.69 SE | 3.5pp |

**⇒ 3.0pp 在 400 题上仍不显著。这与 M1 是同一个错误，只是轻一些。**

### 3.2 修正后的门控：以曲线形态为判据，用配对时间点

**核心思路**：不要用单点端点差，而是用**全部评估点的配对比较**。C1 每 10 步评估一次、100–200 步 ⇒ **10–20 个时间点 × 2 seed = 20–40 个配对观测**，功效远高于单点。

**修正后的 C1 GO 判据（满足任一条）**：

| # | 判据 | 统计量（**事前写死**） |
|---|---|---|
| **(a) 震荡病灶** | `Arm 2 (Stochastic)` 的验证曲线**相邻评估点一阶差分**的标准差 $\sigma_{\Delta}$ 大于 `Arm 1 (Consistent)`，且**在 2 个 seed 上方向一致** | 报每 seed 的 $\sigma_\Delta$ 与比值；**不做显著性检验**（2 seed 测不了），但要求 2/2 同向且比值 $\ge 1.5$ |
| **(b) 信用病灶** | `Arm 2` 训练日志中 `mean A_err > +0.10`（右区）**或** `mean A_rec < −0.15`（左区）稳定出现 | 报**触发步数占比**；要求 $\ge 30\%$ 的步 |
| **(c) 性能病灶** | `Arm 2` 相对 `Arm 1` 的**全部评估点平均**差 $\le -3.0\text{pp}$，且**至少 70% 的评估点同向** | 配对观测 10–20 个；报均值差 + 各点符号 |

**门控 (a) 是主判据**，因为 FEEs 已发表的是**震荡**而不是端点掉点（Fig.6 的两条曲线末段差距远小于中途的尖峰落差）。

### 3.3 修正后的 STOP 判据

> 若 `Arm 2` 与 `Arm 1` 曲线**无形态差异**（$\sigma_\Delta$ 比值 $<1.2$），
> **且** `A_err ≤ 0` 同时 `A_rec ≥ 0`（双边投影再次空转），
> **且** 全部评估点平均差 $>-1.5\text{pp}$
> ⇒ **立刻停机汇报，绝不进 C2。**

---

## 4. 执行计划（按顺序，**任何一步不过门就停**）

### C0-1（0 GPU，**修正版**）—— 先确认日志里有什么

**⚠️ 原指令不可执行**：日志 `rec` 只落盘 `step/loss/R_train/A_err/A_rec/sum_A/grad_norm/q_err`，**没有 `err_shift`/`rec_shift`**。

**请先做这一步（5 分钟）**：打印 `runs/hijack_rl/grpo_m1_biFull_s0.json` 里 `metrics[0]` 的**完整键名**，以及 `A_err`/`A_rec` 是否为**每步一个标量**还是**每组一个列表**。

然后按实际情况二选一：

- **若 `A_err` 是每步标量**（我判断是）：**代理指标** = `A_err` 恰为 0（$\ge -10^{-6}$）的步数占比。
  **注意这是 per-step（60 个值），不是 per-group（480 个），且是 post-shift 值**——只能作为"投影触发过"的**下界证据**（因为 post-shift 恰为 0 才说明 shift 触发了）。
- **若确实需要组级 shift**：必须改代码重跑一小段（**不建议**，成本 > 收益）。

**目的不变**：坐实"双边投影在 MBPP+ 上双侧空转"，此后封存 MBPP+。

### C0-3（0 GPU，**必须先于 C0-2**）—— 环境摸底

**我把它排在 C0-2 之前**，因为 C0-2 的模块要按 C0-3 查到的接口来写。

**请查并回报 4 件事**：

1. **`third_party/EnvAsScaffold` 的 commit hash 与日期**（版本可追溯）。
2. **评估集规模**：SciWorld 与 BFCL-v3 Multi-Turn **各自的评估题数** $N_{\text{eval}}$。
   **⇒ 直接决定 §3.2 门控 (c) 的 SE。Gemini 说的"400+"我在论文里没找到，必须从代码读。**
3. **异质反馈开关的确切位置**：控制 `Intra-group Consistent` vs `Intra-group Stochastic` 的**配置参数名 + 代码行号**。
4. **Advantage 注入接口**：`verl-agent` / 训练循环里计算 GRPO `advantages` 的**函数名 + 行号**，确认能否读取每条轨迹的 `feedback_injected` 与每轮的 `tool_error`。
5. **单卡可行性**：Qwen3-4B + LoRA 跑 200 步的**预估显存与单卡耗时**。

### C0-2（0 GPU，**在 C0-3 之后**）—— 我来写

确认接口后我写 `project/msh/msh/hijack/birga_advantage.py`（零和分层基线 + token-mean 分母 + 连续报错链角色标注 + 单元测试）并 push。
**但注意：单元测试必须覆盖"去均值会改变优势符号分布"这一点**（§2.1），不能只测 Σ=0。

### C1-1（~0.3 GPU·h）—— 2 步冒烟 + 测速

**必须同时测速**，因为 §0-6 的预算还没有实测依据：

- 跑 2 步 `Intra-group Stochastic`，打印：① 同组 8 条轨迹是否同时含 enriched/clean 两类；② 每步是否落盘 `mean A_err`/`mean A_rec`/`mean A_clean`/`sum_A`/`q_err`/`grad_norm`；③ **单步耗时**（换算条/GPU·h）；④ 无 OOM、无子进程超时。
- **⚠️ 沿用 M1 的教训**：子进程 timeout 设为 120s/90s/512 进程（第一版 30s/25s/64 造成假失败，12 作业作废）。

### C1-2（**预算待 C1-1 实测**）—— 复现病灶

**修正后的配置（对齐 FEEs §5.4 Exp4）**：

| 项 | 值 | 理由 |
|---|---|---|
| **基准** | **SciWorld 优先** | **Fig.6 的已发表病灶在 SciWorld 上**（§1.2①） |
| 步数 | **200** | 对齐 Exp4 原文 |
| 模型 | Qwen3-4B-Instruct-2507 | 对齐 Exp4 |
| 算法 | GRPO | 对齐 Exp4 |
| seeds | **2**（0, 1） | 预算控制；**但门控 (a) 只能要求 2/2 同向，不能做显著性** |
| 评估间隔 | 每 10 步 | 给出 20 个配对时间点 |
| 评估环境 | **Standard（无增强）** | 对齐 Exp4 "monitor the validation performance in standard environments" |

**两臂**：`Arm 1 = Intra-group Consistent` / `Arm 2 = Intra-group Stochastic`。

### 🚩 C1 汇报节点（强制停机）

按 §3.2/§3.3 判定。报告必须含：
1. C0-1 的实际日志字段 + 代理指标；
2. C0-3 的 5 项（**特别是 $N_{\text{eval}}$ 与实测 SE**）；
3. 两臂完整曲线（20 个评估点 × 2 seed）+ $\sigma_\Delta$ 对比；
4. `Arm 2` 的 `mean A_err`/`A_rec`/`A_clean`/`q_err` 逐歩序列 + **触发步数占比**；
5. **实测成本**（条/GPU·h、总 GPU·h）。

---

## 5. 论文写作口径（本轮新增）

1. **两条病灶不要混**：组内异质反馈震荡（Fig.6, SciWorld）vs 脚手架依赖（Table 1, BFCL `Miss Param` 41→34）。
2. **`Zero-Sum Bi-RGA` 是一个新方法**，M1 的 null 不能外推；去均值会改变优势符号分布，不只是平移。
3. **门控 (a) 用曲线一阶差分的标准差**，不用端点差——因为已发表的是震荡而非端点掉点。
4. **"BFCL 400+ 环境"在核实前不要写进任何文档。**

---

## 6. 请回复

1. **C0-1（5 分钟）**：`grpo_m1_biFull_s0.json` 里 `metrics[0]` 的**完整键名**，以及 `A_err`/`A_rec` 是每步标量还是每组列表；
2. **C0-3（0 GPU，最高优先）**：5 项环境摸底，**特别是 SciWorld / BFCL 的 $N_{\text{eval}}$**（决定 SE 与门控）与**异质反馈开关的位置**；
3. **确认 §3.2 的修正门控**（用曲线 $\sigma_\Delta$ 而非端点 3.0pp）——**若不同意请说明理由**；
4. **确认 §4 的顺序调整**（C0-3 先于 C0-2，因为模块要按接口写）；
5. **C1-1 冒烟 + 测速**后再开 C1-2，**不要按估算排期**（M1 的预算低估是我自己的错）。

**关键判断**：Pathology-First 的方向我认同，**先确认病灶存在再测方法**是正确的科研顺序。
**但 C1 的原门控会重蹈 M1 覆辙——"掉点 ≥3.0pp"在 400 题上只有 1.2 SE，而"波动方差显著更大"在 2 seeds 下不可测。**
**改成"曲线形态 + 配对时间点"之后，C1 才是一个能判"病灶存在与否"的实验。**
