# 新方向交接：反应式脚手架在 Agentic RL 中的"功劳劫持"

> 基线 `6eb1c7b`。**本文件是给集群的交接单**；完整规格见同目录 `credit_hijacking_playbook.md`（外部模型的手册原文，281 行，权威规格）。
>
> **本文档的定位**：不是复述手册，而是 ① 核实 ② 指出 4 处必须修的设计问题 ③ 给出**重排后的执行顺序**。**执行前请先读完 §2 与 §3。**

---

## 0. 一句话

新方向（功劳劫持 / RGA）**质量远高于我们此前的主线**：有定理、有方法、有双相图、能复用 `BeforeActionHook`、且用 FAIR 绕开了 AppWorld 噪声底。**7 篇引用全部核实为真。**

但有 **4 处必须先修**，其中 **§2.1（AppWorld 的 $p_{\text{rescue}}$ 远低于劫持区）会直接让 Phase 1 触发红灯**，所以我建议**把 Phase 2（MATH-Python）提到 AppWorld 之前**。

---

## 1. 引用核实（**全部通过**）

| 论文 | arXiv | 手册引用 | 核实 |
|---|---|---|---|
| CLEANER | **2601.15141v2** | 2601.15141, ICLR'26 SPOT | ✅ 标题/ID/会议一致 |
| TACA | **2611.11330v1** | 2611.11330, NeurIPS 2026 | ✅ *When Credit Turns Against Tools* |
| PATS | **2607.21419v3** | 2607.21419, AAAI 2027 | ✅ *Policy-Aware Training Scaffolding* |
| MHRL | **2609.04518v2** | 2609.04518 | ✅ *Multi-Harness RL for Coding Agents* |
| LEGO-RL | **2608.17393v1** | 2608.17393 | ✅ 华为技术报告 |
| OpenForge RL | **2607.21557v3** | 2607.21557 | ✅ *under review ICLR 2027* |
| Harness Scaling | **2610.29458v2** | 2610.29458 | ✅ 人大 + IQuest |

**防撞车矩阵的地基是可靠的。** 但见 §2.2——CLEANER 与本文的现象重叠比手册承认的更多。

---

## 2. 四处必须修的设计问题

### 2.1 【最严重】Phase 1（AppWorld）会直接触发红灯 #1

**手册的 Phase 1 假设 $H_{\text{post}}$ 能满足 $p_{\text{rescue}} > \bar R_G$。我们有直接测量说它做不到。**

我们已经在 AppWorld 上跑过 `BeforeActionHook`（G4b-1 与 G10a′，dev_sel 84×k4）：

| 量 | 实测 |
|---|---:|
| 拦截后 3 步内尝试 `apis.phone.login(...)` | **89/91 = 97.8%**（服从率极高，从不重试被拦动作） |
| 拦截后 login 报错率 | 97.8% → **24.7%**（降 4 倍） |
| **但任务级修复** | **仅 1/85**（61/85 登录成功后任务仍失败，`stop_reason` 全是 `completed` = premature_completion） |
| **触发任务成功率** | base 7.0% → cand **7.0%（delta 0.0）** |
| 触发任务占失败 | 114/677 = 16.8% |

**换算成定理 1 的量**：
- $p_{\text{rescue}} = P(R=1 \mid s_t, a_t^{\text{err}}, H_{\text{post}})$ ≈ **1/85 ≈ 1.2%**
- $\bar R_G$（dev_sel 84 的组平均）≈ **7–10%**
- ⇒ **$p_{\text{rescue}}$ 比 $\bar R_G$ 低约 7 倍 —— 我们在 TACA 区，不在劫持区。**

**这正是手册 🔴 红灯 #1 的触发条件**（"实测 $p_{\text{rescue}} \le \bar R_G$… 必须汇报并调整任务难度或增强 $H_{\text{post}}$ 兜底提示"）。

**⇒ 建议**：
1. **Phase 1 之前必须先做一个 0 GPU 的 $p_{\text{rescue}}$ 预检**：用现有 rollout（139 条失败轨迹 + dev_sel 成功轨迹），按任务子类算"拦截后任务成功率"，找出 $p_{\text{rescue}} > \bar R_G$ **且有余量**的任务子集。**这一步不通过，Phase 1 不许提交。**
2. 若现有 hook 达不到，两条路：
   - **选任务子集**：只保留"auth 是唯一阻塞"的任务（我们的 taxonomy：`auth_or_token` 占 139 条失败的 28.1%，其中 `missing_login_or_session` 46.2%；`wrong_credentials` 41%）。
   - **加强 $H_{\text{post}}$**：让 hook 也能处理 `premature_completion`（占 11.5%），否则 61/85 会卡在那里。
3. **或者干脆把 AppWorld 放到最后**（见 §3 的重排）。

### 2.2 CLEANER 与本文的现象重叠比手册承认的更多

CLEANER 摘要原话（已核实 PDF）：

> "Under standard outcome-based reward settings, this noise leads to a critical credit assignment issue, where **erroneous actions are inadvertently reinforced alongside successful outcomes**."

**⇒ "错误动作被连带强化"这个现象 CLEANER 已经明确指出了**，而且它的环境就是 Python interpreter（与 Phase 2 的 MATH-Python 高度重合）、模型就是 4B–7B。

**手册的防守话术（"研究对象不同：被动环境报错 vs 主动脚手架设计"）是对的，但偏薄**——审稿人会说"你把环境换成了脚手架，现象是同一个"。

**⇒ 必须把差异化重新压在这三条上（按强度排序）**：

1. **【最强】"推理期帮助最大的脚手架，训练期伤害最大"** —— 这是 CLEANER 没有的**设计维度**结论：$p_{\text{rescue}}$ 越高，裸模型越差。CLEANER 的 $p_{\text{rescue}}$ 是模型自纠正的副产品，不是设计旋钮。**这条应该做论文的第一句话。**
2. **【强】RGA 与 SAAR 在"报错自救能力"上的正面对立**。CLEANER 明确说它的目标是让模型 "internalizes correct reasoning patterns **rather than error-recovery loops**"——**它把 error-recovery 当成要消除的东西**。本文主张 error-recovery 是**要保留的能力**，且 RGA 不篡改上下文所以能保住它。**这是一个真实的学术分歧，不是包装。**
3. **【中】$p_{\text{rescue}} > \bar R_G$ 的相变条件 + 与 TACA 的双相图**。

**⇒ 论文写作要求**：Related Work 里**必须正面写**"CLEANER 已指出错误动作被连带强化"，然后立刻给出上表三条差异。**不要让审稿人自己发现这个重叠。**

### 2.3 【技术缺口】RGA-Mask 不是"切断伪正信用"，而是给犯错步施加**净负偏置**

手册写 `A' = min(A_i, 0)` at intercepted turns，并描述为"切断伪正信用"。**实际上它做的不止于此**：

| 情况 | 原 A | RGA-Mask 后 |
|---|---:|---:|
| 轨迹最终成功 | $A>0$ | **0**（正质量被移除） |
| 轨迹最终失败 | $A<0$ | $A<0$（不变） |

**⇒ 犯错步的期望优势从 $(p_{\text{rescue}}-\bar R_G)/(\sigma+\epsilon)$ 变成严格为负**（正质量全被移除、负质量全部保留）。
**这不是"中性化"，是"净惩罚"。** 审稿人会说"RGA 就是 SAAR 的轻量版 + 定向惩罚"。

**⇒ 建议补一个真正中性的变体（当前设计里缺）**：

| 变体 | 定义 | 语义 |
|---|---|---|
| **RGA-Zero（新增，必须）** | $A' = 0$ 无论 $A$ 符号 | **真中性**：犯错步既不奖也不罚 |
| RGA-Mask（手册主方案） | $A'=\min(A,0)$ | 净负偏置 |
| RGA-Flip（手册消融） | $A'=-\alpha A$ if $A>0$ | 更强的负偏置 |

**注意手册的消融方向是单向的**：Mask → Flip 是"惩罚越来越强"，**没有往"更中性"方向探索**。RGA-Zero 正好补上这一端，**三档构成完整的惩罚强度扫描**。成本：Phase 0 里加一个臂，约 +1 GPU·h。

### 2.4 【两个缺失的平凡基线】

审稿人一定会问"为什么不直接过滤"：

| 缺失基线 | 定义 | 为什么必须有 |
|---|---|---|
| **Filter（删轨迹）** | 整条含拦截的轨迹不进 batch | 最显然的做法；不测它，RGA 的必要性站不住 |
| **Loss-Mask（删 turn）** | 拦截 turn 从 loss 里删掉（不是从上下文删） | 与 RGA-Mask 的区别是"是否还前向+算梯度"，与 SAAR 的区别是"是否篡改上下文"——**这正好把三者分开** |

**⇒ Phase 0/2 各加这两个臂**（Phase 0 合成环境几乎免费）。

### 2.5 附带：$q$ 是旋钮，但 $p_{\text{rescue}}$ 必须**实测**

手册让 $q \in \{0.2,0.5,0.85,1.0\}$ "允许成功恢复"。**但 $q$ 不等于 $p_{\text{rescue}}$**：
$p_{\text{rescue}} \approx q \times P(\text{模型看到提示后能修好})$。若模型即使看到提示也修不好，$q=1.0$ 仍然 $p_{\text{rescue}}$ 很低。

**⇒ 汇报模板里的"定理 1 核验"必须报**：
- $q$（设定值）
- **$p_{\text{rescue}}$（实测值 = 拦截轨迹的任务成功率）**
- $\bar R_G$（实测组均值）
- $A_{\text{err}}$（被拦截步的平均优势）

**相变点应画在实测 $p_{\text{rescue}}$ 上，不是 $q$ 上。**

---

## 3. 【主要结构建议】重排执行顺序

**手册顺序**：Phase 0 合成 → **Phase 1 AppWorld** → Phase 2 MATH-Python → Phase 3 跨模型。

**建议改为**：Phase 0 合成 → **Phase 2 MATH-Python** → Phase 1 AppWorld（**有条件**）→ Phase 3 跨模型。

**理由**：

| | AppWorld | MATH-Python |
|---|---|---|
| 环境噪声 | 1.5pp 底、SD 1.6pp、同 harness 重跑翻转 21.5–28.8%、44.2% 失败轨迹换次运行就能过 | **确定性，零环境噪声** |
| $p_{\text{rescue}}$ 可达性 | **实测 ≈1.2% << $\bar R_G$ 7–10%**（§2.1） | **linter/traceback 钩子可做成 $p_{\text{rescue}}\to 1$** |
| 与 CLEANER/TACA 可比 | 不可比（它们用 AIME/GPQA/LiveCodeBench） | **直接可比**（同为 Python interpreter + 4B–7B） |
| 训练成本 | 多步 12k 上下文 | 短、单轮 |

**⇒ MATH-Python 是能同时满足"低噪声 + 高 $p_{\text{rescue}}$ + 直接对标竞品"的环境，应该做主战场。**
**AppWorld 降为"真实 agent 环境上的外部效度验证"，且必须在 §2.1 的预检通过后才启动。**

### 3.1 Phase 0 合成环境的具体规格修正（用我们付过学费的三条教训）

我们的合成网格 v1 废过一次，三个缺陷（详见 `资产盘点.md` §3.4B）。**新环境必须避开**：

1. **不要把调用序列写进指令。** v1 的指令逐字列出调用，结果"D 根本不是决策数因子"（ℓ 在 D=1/3/10 上都是 ~65、零样本全格 1.00）。**新环境里"必须先调 `auth_token`"必须是模型自己推断出来的，不能写在题面里**——否则 H_pre 和 H_0 就没有区别了。
2. **$H_{\text{pre}}$ 与 $H_0$ 必须只差"是否提前告知规则"**，不能顺带改变别的（长度、格式、可用 API 列表）。
3. **打分/训练/评测必须用同一形式的目标**（v1 的坑：prompt 要 ```` ```python ```` 却给裸代码打分，导致错配惩罚落在决策 token 上）。

### 3.2 建议的臂表（Phase 0，合成环境）

| # | 臂 | 训练壳 | 备注 |
|---|---|---|---|
| 1 | Bare GRPO | $H_0$ | 基线 |
| 2 | Proactive GRPO | $H_{\text{pre}}$ | 推理期通过率需与 #4 对齐（±3pp） |
| 3 | Reactive GRPO, $q=0.2$ | $H_{\text{post}}(0.2)$ | 弱兜底区（应落入 TACA 区） |
| 4 | Reactive GRPO, $q=1.0$ | $H_{\text{post}}(1.0)$ | 强兜底区（劫持区） |
| 5 | **Reactive + Filter** | $H_{\text{post}}(1.0)$ | **新增平凡基线** |
| 6 | **Reactive + Loss-Mask** | $H_{\text{post}}(1.0)$ | **新增平凡基线** |
| 7 | Reactive + RGA-Zero | $H_{\text{post}}(1.0)$ | **新增真中性变体** |
| 8 | Reactive + RGA-Mask | $H_{\text{post}}(1.0)$ | 手册主方案 |
| 9 | Reactive + RGA-Flip | $H_{\text{post}}(1.0)$ | 手册消融 |
| 10 | Reactive + CLEANER-SAAR | $H_{\text{post}}(1.0)$ | 竞品 |

**10 臂 × 约 1–1.5 GPU·h ≈ 12–15 GPU·h**（手册估 6–8 GPU·h 是按 5 臂算的）。**这仍然在 Phase 0 的 ≤25 GPU·h 预算内。**

### 3.3 Go/No-Go 判据（在手册基础上收紧）

手册的两个 Go 条件都对，我建议**加一条前置**：

**Go-0（前置，不通过就不训 RL）**：
- 实测 $p_{\text{rescue}}(q=1.0) > \bar R_G$ **且有余量**（建议 $\ge 1.5\times$）；
- Step-0 裸模型通过率在 **10%–80%** 之间（避免地板/天花板）；
- $H_{\text{pre}}$ 与 $H_{\text{post}}$ 的 Step-0 通过率相差 **≤3pp**。

**Go-1（现象成立）**：$q=1.0$ 下 Reactive GRPO 的 **FAIR 上升或居高不下**，且 $R_{\text{bare}}$ 显著低于 Proactive GRPO（**≥10pp**）。
**Go-2（RGA 反转）**：RGA-Mask 把 FAIR 压到接近 0，$R_{\text{bare}}$ 反超 Reactive **≥15pp**，且 **ERR 显著高于 CLEANER-SAAR**。

**No-Go（立刻停）**：$q=1.0$ 跑满后 FAIR 降到接近 0 且 $R_{\text{bare}}$ 与 Proactive 持平 ⇒ 机制不成立，**如实汇报，不许改环境凑结果**。

---

## 4. 我们能立刻提供的（0 GPU）

| # | 任务 | 产出 |
|---|---|---|
| **P0-A（最高，Phase 1 的前置）** | 用现有 rollout 算**逐任务子类的 $p_{\text{rescue}}$**（拦截后任务成功率）与 $\bar R_G$，找出 $p_{\text{rescue}}>\bar R_G$ 的子集 | 决定 AppWorld 能不能做、做哪个子集 |
| P0-B | 核实 `BeforeActionHook` 的 `hook_triggered` 是否已写进 trajectory meta（记忆里 eval cell 已有 `hook_counts/hook_fired/before_action`，但 **RL 训练路径需重新确认**） | RGA 的日志前提 |
| P0-C | 把 139 条失败轨迹的 taxonomy 与 auth 子类分解整理成表（`auth_or_token` 28.1%、`missing_login_or_session` 46.2%、`wrong_credentials` 41%、`premature_completion` 11.5%） | 供 $H_{\text{post}}$ 规则设计 |
| P0-D | 核实 `msh/triggers.py` 的特异性审计能直接用于 $H_{\text{post}}$ 规则（手册黄灯 #5 要求成功侧误触发 ≤5%） | 避免误拦截 |

---

## 5. 交接顺序（**请按此执行**）

```
第 0 步  P0-A / P0-B / P0-C / P0-D（0 GPU）        ← 立刻，不占算力
         └─ 若 P0-A 显示 AppWorld 无子集满足 p_rescue > R̄_G
            ⇒ 明确记录"AppWorld 暂缓"，按 §3 重排走 Phase 0 → Phase 2

第 1 步  Phase 0（合成环境，10 臂，12–15 GPU·h）
         └─ 🚩 M1 汇报：Go-0/Go-1/Go-2 + 定理 1 核验（q / p_rescue / R̄_G / A_err）+ 绿黄红审计

第 2 步  Phase 2（MATH-Python，6+2 臂，20–25 GPU·h）  ← 主战场
         └─ 🚩 M3 汇报：6 臂主表 + RGA-Zero/Mask/Flip 三档 + Pareto 前沿图

第 3 步  Phase 1（AppWorld，仅当 P0-A 通过，15–20 GPU·h）
         └─ 🚩 M2 汇报

第 4 步  Phase 3（跨规模/跨族 + 3 seed，15–25 GPU·h）
         └─ 🚩 M4 汇报
```

**红线（沿用手册 §5.2，我确认全部必要）**：
1. AppWorld 实验必须显式加载 `model/Qwen3-4B-theta0-merged`，启动前断言 base/adapter 路径，**严禁静默回退 raw base**（我们因此作废过 E50）。
2. **所有 rollout 逐条逐 turn 落盘**（含 `hook_triggered` / `turn_reward` / `advantage` / `token_count`）——本项目多条最强结论来自 0 GPU 二次分析。
3. 新实验统一放 `runs/hijack_rl/`，**不复用旧 slurm 的硬编码路径**（旧脚本有 `MSH_STUDENT` 缺失 → 静默用错模型的先例）。
4. 所有对比用**配对检验**（McNemar / 配对置换 / 聚类 bootstrap），不只报单次均值差。
5. **诚实红线**：若 Phase 0 未出现 FAIR 上升或 $R_{\text{bare}}$ 退化，**如实汇报并立即停止**，不篡改环境。
6. **（新增）** 跨模型（8B/Mistral）若用 warm-start，**必须写明 warm-start 数据由谁生成**；本项目 8B warm-start 用的是 4B 数据，导致分布距离类结论只能是上界。**建议 Phase 3 直接从 base instruct 训 LoRA GRPO，绕开这个问题。**

---

## 6. 我对这条新方向的判断（供参考）

**为什么它比原主线强**：
- **有定理**（$p_{\text{rescue}}>\bar R_G$ 的相变条件），不是只有相关性。
- **有方法**（RGA，1 行代码），能回答"so what / 你能修吗"。
- **有反直觉的核心张力**："推理期帮助最大的脚手架，训练期伤害最大"。这是可以上标题的那句话。
- **绕开了我们的噪声底**：FAIR（首次拦截率）是低噪声机制指标；主战场放在零噪声的 MATH-Python。
- **能复用 `BeforeActionHook`**（我们真跑过，服从率 97.8%，机制指标干净）。
- **与 TACA 构成完整双相图**，理论位置漂亮。

**我认为的三个风险（按严重性）**：
1. **CLEANER 的现象重叠**（§2.2）——必须靠"设计维度"（$p_{\text{rescue}}$ 是旋钮）和"error-recovery 该不该保留"这两条立住。
2. **AppWorld 的 $p_{\text{rescue}}$ 达不到**（§2.1）——已量化（1.2% vs 7–10%），所以建议把主战场搬到 MATH-Python。
3. **RGA 的净负偏置**（§2.3）——需要 RGA-Zero 补齐中性端，否则会被读成"定向惩罚"。

**我建议论文的一句话 claim 改成**：
> 推理期帮助最大的脚手架，训练期伤害最大：当反应式兜底的成功率超过组平均奖励时，结果奖励 RL 会给"犯错步"分配正的期望优势，把模型训成"先犯错、等壳救"——带壳分数越刷越高，裸模型越训越差。一行优势掩码（RGA）即可切断这条路径，且不牺牲报错自救能力。

---

## 7. 请回复

1. **P0-A**（0 GPU，最高）：逐任务子类的 $p_{\text{rescue}}$ 与 $\bar R_G$——**决定 AppWorld 做不做、什么时候做**；
2. **P0-B**：确认 `hook_triggered` 在 RL 训练路径可用；
3. **是否接受 §3 的重排**（Phase 0 → Phase 2 → Phase 1 → Phase 3）；
4. **是否接受新增的 3 个臂**（Filter / Loss-Mask / RGA-Zero）——Phase 0 成本从 6–8 涨到 12–15 GPU·h，仍在预算内；
5. Phase 0 的 10 臂规格确认后即可开工，**M1 汇报后等审阅再进 Phase 2**。
