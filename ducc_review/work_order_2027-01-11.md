# 2027-01-11（执行 Gemini v8.5 · 双轴度量 + prompt 50% 决战）：TIM 定义好；**三处要修正**

> 基线 `355f666`。**本轮无新代码。**
> **v8.5 的双轴框架与 HC-GRPO 定位我都同意，TIM 的定义尤其干净。** 但有三处要修正，其中一处我已提过两次。

## 0. 一句话

1. **采纳双轴框架**：$\text{MGM}_{\text{sign}}$（沿用历史，全部可比）+ $\text{MGM}_{\text{mag}}$ / $\Delta A_{\text{clean-assist}}$ + **TIM**。
   **TIM 的定义干净**：以**未分层的 vanilla 优势 $A^{\text{van}}$ 为唯一参照系**，$\text{TIM}=\frac{\sum|A^{\text{final}}-A^{\text{van}}|n_{\text{tok}}}{\sum|A^{\text{van}}|n_{\text{tok}}}$，**同时覆盖模块 1 与模块 2**。
2. **【修正 1 · 我第二次提】`scaleMatched` 的系数必须是预注册固定值，不能是"biFull 的实时 TIM"**——两臂独立 run、不同 batch，跨臂耦合会让对照臂依赖处理臂。
3. **【修正 2】核心五臂漏掉了发表的基线 `tacaAP`**——TACA（`arXiv:2611.11330`）是外部基线，主表缺它就没法说"我们超过 TACA"。**⇒ 建议 6 臂（+4.5 GPU·h）；`biGroup` 仍可延后。**
4. **【修正 3】预算低估**：22.5 GPU·h 沿用弱档实测，但 **prompt 50% 上下文更长（蓝图 +570 字符）、轮数更多（rec 36% vs 弱档 5.2%）⇒ 单步必然更贵**。**Step 2 冒烟必须同时测速。**
5. **1 seed 的 `≥ +3.0pp` 是筛子不是证据**（avg@4 下差 SE≈1.55pp ⇒ 约 1.9 SE，且只有 1 个 seed）。

---

## 1. 采纳的（v8.5 做对的）

| 项 | 判定 |
|---|---|
| **Q1 双轴解耦并列（方案 A）** | **✅ 同意**。不推翻历史 MGM，所有旧数字（MBPP+ ≈0% / 弱档 4.86% / BFCL 12.54% / prompt50% 6.5%）无缝可比 |
| **TIM 的定义** | **✅ 很干净**。以 $A^{\text{van}}$ 为唯一参照，天然同时覆盖模块 1（幅度平移）与模块 2（符号截断） |
| **$\Delta A_{\text{clean-assist}}$ 作机制指标** | **✅ 同意**。共享基线下恒为 0（劫持），分层后拉开到 0.0733 ≈ 0.29σ |
| **Q2「HC-GRPO」统一抽象** | **✅ 同意**。FEEs 的观测级与 prompt 50% 的提示级，在数学上面对同一病灶：**同一组内两个不同条件成功率分布共享一个均值**。**⇒ 引用 FEEs Fig.6 作动机成立** |
| **Q3 70% 异常只做 0 GPU 排查** | **✅ 同意**（1.8 SE，不阻塞） |
| **Q5 三大支柱重排** | **✅ 同意**：① 组级盲区 ② 双轴度量学与边界律 ③ prompt 50% 闭环 |
| Step 2 冒烟看 `delta_A_clean_assist > 0` / `MGM_sign > 5%` / `TIM > 10%` | **✅ 同意**（这是"干预是否活跃"的检查） |

---

## 2. 三处修正

### 2.1 【修正 1】`scaleMatched` 用预注册固定系数（**我第二次提**）

**v8.5 写**："`scaleMatched`（等量均匀缩放对照：**按 `biFull` 同等总干预量 TIM 缩放**）"，Step 1 ③ "确认 `scaleMatched` 对齐 `biFull` 的 TIM"。

**问题**：**两臂是独立 run、不同 batch。** 若 `scaleMatched` 的缩放系数取自 `biFull` 的 TIM，**对照臂的行为就依赖处理臂的 batch** ⇒ 跨臂耦合，两者不再是独立对照。

**我第一次提是 `work_order_2026-12-31f.md` §1.1**（当时 v7.8 给了固定系数作为备选）。**v8.5 的措辞又回到"按 biFull 同等 TIM"，需要明确。**

**⇒ 规则**：
1. **Step 2 冒烟在 `prompt 50%` 上测出 `biFull` 的 TIM**，记作 $\text{TIM}_{\text{ref}}$；
2. **预注册固定系数 $\gamma_{\text{ref}} = 1 - \text{TIM}_{\text{ref}}$**；
3. **`scaleMatched` 全程用这个常数**，不随 batch 变；
4. **报告里写明"系数由 Step 2 预注册，两臂完全独立"**。

**⚠️ 若坚持用实时 TIM，必须说明两臂共享同一 batch（同一 seed + 同一数据序），否则不可比。**

### 2.2 【修正 2】加回 `tacaAP`（6 臂）

**v8.5 的核心五臂**：`vanilla` / `biStrat` / `biTraj` / `biFull` / `scaleMatched`；`tacaAP` 与 `biGroup` 延后。

**问题**：**`tacaAP` 是发表的外部基线**（TACA，`arXiv:2611.11330`）。主表缺它，就无法写"我们超过 TACA"——而这正是论文需要的定位。

**⇒ 建议 6 臂**（`vanilla` / `tacaAP` / `biStrat` / `biTraj` / `biFull` / `scaleMatched`），成本 +4.5 GPU·h。

**`biGroup` 仍可延后**：它在 BFCL 离线已有 `0/10 vs 10/10` 的铁证，训练期对比是补充而非必需。

**（若预算实在紧，优先保 `tacaAP` 而不是 `biStrat` 或 `biTraj` 单臂——单臂可以后补，外部基线不能缺。）**

### 2.3 【修正 3】预算低估，Step 2 必须测速

| 项 | 值 |
|---|---:|
| v8.5 估 | 5 臂 × 60 步 × 4.5 GPU·h = **22.5 GPU·h**（沿用弱档实测） |
| **为什么低估** | prompt 50% **上下文更长**（蓝图 +570 字符）、**轮数更多**（rec 36% vs 弱档 5.2%）⇒ 单步必然更贵 |
| 6 臂版本 | 若单步成本涨 30% ⇒ **6 × 60 × 5.9 ≈ 35 GPU·h** |

**⇒ Step 2 的 5 步冒烟必须同时报告实测单步成本，预算以实测为准。**

---

## 3. 统计口径（沿用并重申）

**门控 `biFull − vanilla ≥ +3.0pp`（seed 0）是筛子，不是证据**：

| 项 | 值 |
|---|---:|
| MATH-500 n=500、avg@4 | 每臂 SE ≈ **1.10pp** |
| 差值 SE | ≈ **1.55pp** |
| +3.0pp | ≈ **1.9 SE** |
| seed 数 | **1** |

**⇒ 过门后必须补 seed 1 / 2，且要求两个 seed 方向一致。**

**预注册退化框架**（与弱档一致）：**主读数是"相对基座 0.410 的退化量"**。
弱档 60 步导致 vanilla **−5.27pp（z=−2.39 显著退化）**，所以 `prompt 50%` 很可能也是净退化。
**⇒ 论文应写"Bi-RGA 缓解 agentic RL 的退化"，不是"提升准确率"——除非确实超过 0.410。**

---

## 4. 执行清单

### Step 1（0 GPU，最高优先）：双轴日志修复 + 70% 核查

| # | 任务 |
|---|---|
| 1 | **在 `birga_advantage.py` 里同时保存 `vanilla_adv`**（$= (R-\mu_G)/\sigma_G$，共享基线），与 `base_adv`（分层后）并列 |
| 2 | **新增落盘**：`MGM_sign`（历史定义）/ `MGM_mag` / `TIM` / `delta_A_clean_assist` |
| 3 | **在 `prompt 50%` 的离线 R-2 数据上算出精确 TIM**，验证是否 ≈ 13.8%（我的是解析估算） |
| 4 | **确认 `scaleMatched` 用预注册固定系数**（§2.1），不是实时 TIM |
| 5 | **补报 R-2 四格**的 `parse_fail`（双口径）/ `mean_turns` / `frac_mixed_groups` / `protocol_omission_rate` |

**⚠️ TIM 的实现前提**：每个臂必须在**同一个 batch** 上同时算出 `A^van` 与 `A^final`。成本可忽略（多一次减法除法）。

### Step 2（~0.4 GPU·h）：`prompt 50%` 5 步冒烟

**必报**：
- `delta_A_clean_assist > 0`、`MGM_sign > 5%`、**`TIM > 10%`**；
- `loss` / `grad_norm` 正常、**单步耗时稳定（同时用于测速）**；
- **`lr=1e-6` 在 prompt 50% 上是否也像弱档那样全程掉分**（若掉，报告 `grad_norm` 供判断是否微调）；
- **`biFull` 的实测 TIM**（供 Step 3 预注册 `scaleMatched` 系数）。

**⚠️ 若 TIM 实测远低于 10%（比如 <5%），先停下汇报**——那说明模块 1 在 `prompt 50%` 上仍是接近 no-op，七臂跑了也白跑。

### Step 3（**预算待 Step 2 测速**）：`prompt 50%` **6 臂** 60 步 seed 0

| 臂 | 模块 1 | 模块 2 |
|---|---|---|
| `vanilla` | ✗ | ✗ |
| **`tacaAP`** | ✗ | 工具轮整体投影到 $\ge0$（**外部基线**） |
| `biStrat` | ✓ | ✗ |
| `biTraj` | ✗ | ✓ |
| `biFull` | ✓ | ✓ |
| `scaleMatched` | ✗ | 预注册固定系数均匀缩放 |

**每 20 步在严格 Bare（无蓝图）的 MATH-500 上评测，avg@4**；同步记录 `ERR` / `exec_error_rate` / 训练 `R_hint` / `R_no_hint` / **双轴三指标**。
**保存 step-60 完整 checkpoint（含优化器状态）。**

### Step 4

E120 seed 1 续训跑完（**不追加 seed 2**）。

---

## 5. 请集群回复

1. **Step 1（0 GPU，最高优先）**：双轴三指标在 `prompt 50%` 离线数据上的**精确值**（尤其 TIM，验证是否 ≈13.8%）；**确认 `scaleMatched` 用固定系数**。
2. **R-2 四格的** `parse_fail` / `mean_turns` / `frac_mixed_groups` / `protocol_omission_rate`。
3. **Step 2（0.4 GPU·h）**：5 步冒烟的 `TIM` / `delta_A_clean_assist` / `MGM_sign` / `grad_norm` / **实测单步成本**。
4. **确认 6 臂（加回 `tacaAP`）**。

**关键判断**：v8.5 的**双轴框架是本项目最有 Taste 的一步**——"只数符号错配会系统性漏掉 prompt 型脚手架的功劳劫持"是一个关于**如何度量**的方法学发现，比又一个 +1.5pp 有价值得多。**TIM 以 $A^{\text{van}}$ 为唯一参照系的定义尤其干净。**

**我要改的三处都是为了让这个框架站得住**：
① **`scaleMatched` 用固定系数**（否则对照臂依赖处理臂，审稿人会打）；
② **加回 `tacaAP`**（否则主表缺外部基线）；
③ **预算按实测**（prompt 50% 必然比弱档贵）。
