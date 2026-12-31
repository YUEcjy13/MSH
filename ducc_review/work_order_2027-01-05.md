# 2027-01-05（执行 Gemini v8.2）：**数字全部核实正确**（文件名错）；但 200 步探路有个 seed 选择偏差

> 基线 `d354b3e`。**本轮无新代码。**
> **v8.2 我基本同意，且它的 TACA 校准数字我逐个核过——全部正确。** 但有两处要修正。

## 0. 一句话

1. **【核实】Gemini 引的 TACA 数字全部正确**（但文件是 `TACA.pdf` **Table 4**，**不存在 `TACA_2.pdf`**，别去找）。
   `Qwen2.5-7B-Instruct` MT-GRPO → TACA：**MATH500 +1.85pp**（68.92→70.77）、**AIME24 +6.49pp**、**AMC23 +3.67pp**、**OlympiadBench +3.20pp**、**GSM8K −0.33pp**、Avg +3.38pp。
2. **⇒ 这是极有价值的校准**：**完整 TACA（三个组件 + 全参数 + 长训练）在 MATH-500 上只涨 +1.85pp**；我们**只开模块 2、只 LoRA、只 60 步**就拿到 +1.67pp。**⇒ 效应量尺度是同一档的，60 步 null 不是"方法不行"。**
3. **⇒ MATH-500 是 TACA 最弱的基准**（+1.85pp），AIME24 是它的 3.5 倍。**⇒ Gemini 建议在 OlympiadBench 上评测已有 checkpoint，这条我强烈同意——这是最便宜的高价值实验。**
4. **【修正 1】200 步探路有 seed 选择偏差**：v8.2 说从 **seed 0** 续训，但 **seed 0 正是 biTraj 拿 +4.4pp 的那个 seed**。用它验分叉会偏向"找到分叉"。**⇒ 改为 seed 0（最好）+ seed 1（最差，biTraj −1.4pp）两臂 = 42 GPU·h。**
5. **【修正 2】Figure 2 的"step 200"是读图不是原文**：caption 只说 "peaks and then falls"、x 轴 0–500，**没给峰值位置**。**⇒ 若退化在 300+ 步，200 步 STOP 会误判"不存在"。** 见 §2.2 的补救。

---

## 1. 核实：TACA Table 4（`TACA.pdf`，Qwen2.5-7B-Instruct）

| 基准 | MT-GRPO | TACA | Δ |
|---|---:|---:|---:|
| MATH500 | 68.92 | 70.77 | **+1.85pp** |
| AIME24 | 11.86 | 18.35 | **+6.49pp** |
| AIME25 | 8.02 | 13.43 | +5.41pp |
| AMC23 | 44.11 | 47.78 | **+3.67pp** |
| OlympiadBench | 33.77 | 36.97 | **+3.20pp** |
| GSM8K | 88.84 | 88.51 | **−0.33pp** |
| Avg | 42.59 | 45.97 | +3.38pp |

**两条可直接用的结论**：
1. **完整 TACA 在 MATH-500 上只 +1.85pp** ⇒ 我们的 +1.67pp（模块 2、LoRA、60 步）**在效应量尺度上与它同档**。
2. **MATH-500 是 TACA 提升最小的基准**（GSM8K 甚至 −0.33pp）⇒ **在 MATH-500 上判"方法无效"是选错了战场。**

**⚠️ 文件名纠正**：v8.2 反复写 `TACA_2.pdf`，**仓库里只有 `TACA.pdf`**（`arXiv:2611.11330v1`）。请勿寻找不存在的文件。

---

## 2. 两处修正

### 2.1 【修正 1】200 步探路的 seed 选择偏差

v8.2 §1 阶段 1："直接从已保存的 **step 60 checkpoint（seed=0）** 续训 `vanilla` 和 `biTraj` 到 step 200"（21 GPU·h）。

**问题：seed 0 是 biTraj 表现最好的那个 seed（+4.4pp）。** 用它验证"分叉是否真实发生"，**会偏向找到分叉**——审稿人会直接问"你是不是挑了走运的那个 seed"。

**⇒ 改为双 seed 探路（42 GPU·h）**：

| seed | step 60 的 biTraj − vanilla | 角色 |
|---|---|---|
| **seed 0** | **+4.4pp** | 对我们最有利 |
| **seed 1** | **−1.4pp** | 对我们最不利 |

**判据升级**：**两个 seed 在 step 120–200 区间都出现 `biTraj − vanilla ≥ +3.5pp`** 才算 GO。
**⇒ 若只有 seed 0 出现、seed 1 不出现，那不是分叉，是 seed 0 的延续。**

成本：2 seed × 2 臂 × 140 步 × 0.075 GPU·h/步 = **42 GPU·h**（比 21 多一倍，但换来"最好+最差两个 seed 都验"）。

### 2.2 【修正 2】"step 200" 是读图，不是原文

**`TACA.pdf` Figure 2 caption 原文**：
> "Training dynamics of MT-GRPO. (a) Validation accuracy **peaks and then falls** below the non-agentic reference."

**x 轴 0–500 步。caption 没给峰值位置。** v8.2 说"从 step 200 之后才急剧崩塌（前 200 步一直在上升）"——**这是读图，我无法从文本核实。**

**风险**：若退化实际发生在 **step 300+**，我们的 60→200 探路会**看不到分叉**，而 v8.2 的 STOP 条件会让我们"果断止损"，**实际上是把真信号判成不存在。**

**⇒ 补救（写进 STOP 分支）**：若 200 步 STOP，**不要立刻放弃弱档**，而是：

> **跑单臂 `vanilla` 到 500 步（约 30 GPU·h）**，只为定位"退化到底在哪一步开始"。
> - 若 vanilla 在 300–500 步出现退化 ⇒ **分叉窗口在 300+**，把 `biTraj` 也续到那里再比；
> - 若 vanilla 到 500 步仍不退化 ⇒ **弱档确实没有退化病灶**，那时 STOP 才是有据的。

**⇒ 这条比"直接 STOP"多花 30 GPU·h，但避免了把"窗口没对上"误判成"方法无效"。**

---

## 3. 执行指令

### P0（0 GPU，最高优先）两项核查

| # | 核查 | 判据 |
|---|---|---|
| 1 | **60 步 `strong` 用的是不是旧版 `D2_wrong` 诊断** | 归档 `feedback_tokens_per_ep` 与 err 轮数；确认后**冻结旧版 strong** |
| 2 | **`math_eval.py` 是 `temperature=0` 还是 0.6** | 若随机 ⇒ **200 步探路改 `avg@4`**（SE 2.15 → 1.07pp） |

### P1（~5 GPU·h，avg@1）：**OlympiadBench 离线评测已有 9 个 checkpoint**

**这是本轮性价比最高的实验——不需要重训。**

- 用已有 `vanilla / biTraj / scaleMatched` × 3 seed × step 60，在 **OlympiadBench（675 题）** 上评测；
- **先确认 OlympiadBench 数据本地是否已有**（没有则先下载，文件不大）；
- **成本**：675 题 × 9 ckpt × ~3 s/ep ≈ **5.1 GPU·h**（avg@1）；**avg@4 则 20 GPU·h**。

**必报**：三臂 × 3 seed 的 OlympiadBench 准确率、均值、sd、`biTraj − vanilla` 的配对差与 SE。
**同时汇总 step 60 的 `ERR` / `exec_error_rate` 三 seed 均值**——看工具健康度是否已先于准确率分叉。

**⚠️ 预注册预期**：若 OlympiadBench 上的效应量**大于** MATH-500（+1.67pp），那是**支持性证据**（MATH-500 是 TACA 最弱的战场）；若更小或为负，如实记。

### P2（~42 GPU·h）：200 步双 seed 分叉探路

从 step 60 续训 **seed 0 与 seed 1** 的 `vanilla` 与 `biTraj` 至 step 200，每 20 步评测（MATH-500，**若 P0-2 判定随机则用 avg@4**）+ `exec_error_rate` + `ERR`。

**GO 条件（两 seed 都满足）**：step 120–200 区间 `biTraj − vanilla ≥ +3.5pp`，**或** `vanilla` 明显退化 / `exec_error_rate` 恶化幅度比 `biTraj` 高 ≥ 8pp。
**STOP 条件**：两 seed 到 step 200 都无退化且差距 `< 2.0pp` ⇒ **转 §2.2 的 vanilla-only 500 步定位**，**不要直接放弃**。

### P3（并行，~0.6 GPU·h）：E1 强反馈右区解锁

E1（定理/原理名注入，零数值/步骤泄露）→ `n=60` 泄露天花板测试（**< 5pp**）→ 128-ep P2 诊断，验证 `R_strong − R_weak ≥ +10pp` 且组内 `A_err | R=1` 劫持显著。

**过门后**在右区跑 `vanilla / biStrat / biTraj / biFull / scaleMatched`，完成双向闭环。

---

## 4. 请集群回复

1. **P0 两项核查（0 GPU）**——尤其评测的 temperature。
2. **OlympiadBench 数据是否本地已有**（P1 的前置）。
3. **P1 结果**（~5 GPU·h，最高性价比）。
4. P2 双 seed 探路。

**关键判断**：v8.2 的 TACA 校准我逐个核过，**数字全对**（只是文件名写成了不存在的 `TACA_2.pdf`）。
**这个校准改变了 60 步 null 的解读：完整 TACA 在 MATH-500 上只 +1.85pp，我们模块 2 + LoRA + 60 步拿到 +1.67pp，是同一尺度。**

**⇒ 而 MATH-500 恰是 TACA 提升最小的战场（AIME24 是它的 3.5 倍）。所以最该做的不是加步数，是换战场——用已有的 9 个 checkpoint 在 OlympiadBench 上测一遍，5 GPU·h，不需要重训。**

**⚠️ 我唯一要改的是探路的 seed：v8.2 用 seed 0，而 seed 0 正是最走运的那个（+4.4pp）。改成 seed 0 + seed 1（最好+最差），42 GPU·h，换"两个方向都验过"。**
