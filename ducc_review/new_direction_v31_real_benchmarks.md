# 新方向交接（v3.1）：全面转向真实开源基准

> 基线 `15c42d5`。权威规格 = `ducc_review/credit_hijacking_playbook.md` + 外部模型 v3.1（`/home/work/cjy/新idea_功劳劫持/gemini2agent.md`）。
> **本文件 = ① 全局说明（让集群理解我们在做什么、为什么走到这里）② 我对 v3.1 的核实与 6 处修正 ③ Phase 0 的确定性执行清单。**

---

# 第一部分：全局（请先读完这一节再动手）

## 1.1 我们在研究什么

**一句话 claim**：
> 在结果奖励强化学习（GRPO）中，**推理期帮助最大的反应式脚手架，训练期伤害最大**：当反应式兜底（拦截/重试钩子）的救援成功率超过组平均奖励时，GRPO 会给"被拦截的犯错动作"分配**严格为正的期望优势** ⇒ 模型学会"先犯错、等壳救" ⇒ 带壳分数越刷越高、首次犯错率反升、**脱壳裸模型越训越差**。

## 1.2 核心数学

设 GRPO 采样 $G$ 条轨迹、二值奖励 $R_i$、组均值 $\bar R_G$、组标准差 $\sigma_G$，$A_i=(R_i-\bar R_G)/(\sigma_G+\epsilon)$（广播到该轨迹所有 token）。被拦截错误动作的期望优势：

$$\mathbb E[A\mid a_t^{\text{err}}]=\frac{p_{\text{rescue}}-\bar R_G}{\sigma_G+\epsilon}$$

**⇒ 劫持条件：$p_{\text{rescue}}>\bar R_G$。**

### 1.2.1 【我推导的等价形式】$p_{\text{rescue}} > p_{\text{clean}}$

按"轨迹是否含被拦截错误"分解：设 $q_{\text{err}}$=拦截率、$p_{\text{rescue}}=P(\text{成功}\mid\text{含被拦错误})$、$p_{\text{clean}}=P(\text{成功}\mid\text{不含})$，则 $\bar R_G=q_{\text{err}}p_{\text{rescue}}+(1-q_{\text{err}})p_{\text{clean}}$，于是

$$\boxed{p_{\text{rescue}}>\bar R_G \iff p_{\text{rescue}}>p_{\text{clean}}}\quad(q_{\text{err}}<1)$$

**为什么重要**：$\bar R_G$ 随拦截率漂移，$p_{\text{clean}}$ 不会 ⇒ **后者才是可设计、可直接测量的量**。

### 1.2.2 【外部模型给的推广】多轮/变长轨迹用 $\bar m_{\text{err}}^\pm$

精确充要条件是 **$\bar m_{\text{err}}^+>\bar m_{\text{err}}^-$**（成功轨迹里被拦截错误 token 的平均数 > 失败轨迹里的）。我验证过它在单次等长拦截时退化回 $p_{\text{rescue}}>p_{\text{clean}}$，链条自洽。
**⚠️ 解析系数未验证**：外部模型给的 $\frac{\sigma_G}{\bar L}(\bar m^+-\bar m^-)$ 与我推的 $\frac{1}{\bar L(\sigma+\epsilon)}[(1-\bar R_G)\bar m^+-\bar R_G\bar m^-]$ 不一致 ⇒ **只报符号条件与实测 $C_{\text{hijack}}=\frac1N\sum_i m_i^{\text{err}}A_i$，不报解析系数。**

## 1.3 解法：Rescue-Gated Advantage (RGA)

对**整个被拦截 turn**（含思考 CoT + 动作 token）门控：

| 变体 | 被拦截 turn 的优势 | 语义 |
|---|---|---|
| Vanilla GRPO | $A_i$ | 劫持区 |
| **RGA-Zero** | $0$（无论符号） | **严格中性**（与 turn-level loss-mask 数学等价） |
| **RGA-Mask** | $\min(A_i,0)$ | 净负偏置（正质量移除、负质量保留） |
| RGA-Flip | $-\alpha A_i$ if $A_i>0$ | 强惩罚端 |

未拦截的修复 turn **完整保留** $A_i>0$，**不篡改上下文**（完全 on-policy）。

## 1.4 四大核心指标

| 指标 | 含义 | 为什么用它 |
|---|---|---|
| **FAIR ↓** | 首次尝试触发拦截的比例 | **极低噪声**，直接测"习得性无助" |
| **$R_{\text{bare}}$ ↑** | 拆掉脚手架后的裸模型通过率 | 度量真实内化 |
| **$R_{\text{scaff}}$ ↑** | 保留脚手架的带壳通过率 | 度量带壳表现 |
| **ERR ↑** | 测试时注入一次报错后的单步自救率 | **一刀切开 RGA 与 CLEANER-SAAR** |

## 1.5 我们已经排除的东西（**不要重建**）

| 环境 | 状态 | 卡在哪 |
|---|---|---|
| **AppWorld**（真实多步 agent） | ❌ 主战场排除，**保留为左区锚点** | $p_{\text{rescue}}=1.2\%\ll\bar R_G=7\text{–}10\%$（85 个 hook 事件仅 1 个任务成功，61/85 登录成功后仍因 premature_completion 失败）；7 个触发器只有 phone auth 过特异性门，**4 个 lift<1** |
| **MATH + Python 钩子** | ⚠️ 未定（n=20 不可判） | $p_{\text{rescue}}=4/17=0.235$ vs $\bar R_G=7/20=0.350$，**Fisher p=0.495**；失败多为数学能力，钩子救不了 |
| **合成 v1–v3** | ❌ 排除 | 天花板（H0=1.00）或饱和（$R=1.00,\sigma_G=0$） |
| **合成 v4**（独立双错） | ❌ 排除 | **外部模型的"独立双错不可能引理"**：两个独立子问题 A（易修、全召回）+ B（难修）⇒ $p_{\text{clean}}=p_B$、$p_{\text{rescue}}=q p_B\le p_B$。**我另验证：钩子召回率 $r<1$ 也救不了** |
| **候选 1 自造 SQL 沙盒** | ❌ **本轮正式放弃** | 集群发现**结构性上限**：$H_{\text{pre}}$ 已含全部隐藏信息（schema）⇒ $R(H_{\text{post}})$ 永远追不上；且 $q_{\text{err}}=1.00$ ⇒ $p_{\text{clean}}$ 无样本 |

## 1.6 为什么放弃自造合成环境（v3.1 的判断，我同意）

自造题效率低、规模小、易被审稿人质疑"为了公式硬凑玩具题"。**真实开源基准 + 真实开源脚手架**同时解决：外部效度、审稿人可信度、样本量（统计功效）、可与 CLEANER/TACA 头对头。

---

# 第二部分：我对 v3.1 的核实与 6 处修正

## 2.1 v3.1 采纳了我的核心结论（确认有效）

**纠偏 ②（最重要）**：**作废"H_pre 与 H_post 信息逐字一致"**。这正是我上一轮的分析结论——**信息相同时 $H_{\text{post}}$ 永远追不上 $H_{\text{pre}}$（它多一个待修缺陷的负担），所以"推理期帮助最大、训练期伤害最大"逻辑上不可能成立。**

v3.1 的审稿人防守话术很好，我确认采纳：
> 我们在起点给了 $H_{\text{post}}$ **更高的信息优势与更高的 Step-0 推理分**（$R(H_{\text{post}})>R(H_{\text{pre}})$），结果跑完 GRPO 脱壳后，$H_{\text{post}}$ 训出来的裸模型**反而输给** $H_{\text{pre}}$——这让悖论**更具说服力**。

**纠偏 ①（严禁 G=1）**：**这条是对的，而且是我的错。** GRPO 的组是**同一道题的 $G$ 条 rollout**；$G=1$ 时 $\bar R_G=R_1$、$\sigma_G=0$ ⇒ **$A_1=0$，完全没有梯度**。pilot11 报的 $\sigma=0.50$ 是把 10 道不同题**池化**算出来的，**不是 GRPO 的 $\sigma_G$**。

## 2.2 【修正 1】"严禁 G=1"要分清哪些量受影响

不要过度纠正：

| 量 | $G=1$ 是否可用 | 说明 |
|---|---|---|
| $p_{\text{rescue}}$ / $p_{\text{clean}}$ / $q_{\text{err}}$ / $R$ | **可用**（是边际率） | 只是**功效不足**（n=10 ⇒ 5/10、6/10，CI 极宽） |
| **$\sigma_G$ / $\bar R_G(x)$ / 有效混合组占比 / $C_{\text{hijack}}$** | **不可用** | 这些是**单题组内量**，$G=1$ 时无定义 |

**⇒ 规则**：预检一律 **$N=80$ 题 × $G=4$**（320 条轨迹）；但**不要**因为"之前用了 G=1"就否定 pilot 的 $p_{\text{rescue}}$/$p_{\text{clean}}$ 读数——那部分是有效的，只是太吵。

## 2.3 【修正 2】M0 的 Go 条件与指标表不一致，必须收紧

v3.1 的指标表写"差值 $p_{\text{rescue}}-p_{\text{clean}}$（**期望 ≥ +10pp**）"，但 **Go 条件只写"$C_{\text{hijack}}>0$"**。**$C_{\text{hijack}}>0$ 太松**——n=320 时一个 +2pp 的差就能让符号为正，而那完全可能是噪声。

**⇒ Go 条件收紧为**：
- **$p_{\text{rescue}}-p_{\text{clean}}\ge+10\text{pp}$，且其 95% Wilson CI 下界 > 0**；
- 且 **$C_{\text{hijack}}>0$**（两者都要）；
- 有效混合组占比 **≥35%**；$q_{\text{err}}$ **≥15%**。

## 2.4 【修正 3】"有效混合组占比 ≥35%"这个阈值依赖 $G$，要报 $G$

$G=4$ 时：真成功率 $p=0.5$ 的题 $P(\text{混合})=1-2(0.5)^4=87.5\%$；$p=0.1$ 的题只有 **5.2%**；$p=0.9$ 的题同样 5.2%。
**⇒ 35% 这个阈值在 $G=4$ 下大致等价于"多数题的成功率落在 0.15–0.85"**。**报告时必须写明 $G$**，换 $G$ 阈值就变。

## 2.5 【修正 4】Phase 3 预算又低估了约 2×

v3.1 给 Phase 3 的估算是 25–35 GPU·h。但它自己的规格是：
- `Qwen3-8B` 与 `Mistral-7B` 各跑核心 4 臂 = **8 次运行**（7B/8B 比 4B 慢，H100 上约 5–8h/次）⇒ **40–64h**
- 核心 4 臂补 3 seed（Phase 1 已跑 1 seed，补 2 个）= **8 次运行**（4B，约 3.5–5h/次）⇒ **28–40h**

**⇒ Phase 3 实际 68–104 GPU·h，不是 25–35。** 全项目合计 **≈120–175 GPU·h**（v3.1 隐含 ≈78–107）。

**⇒ 必须给取舍顺序**（见 §5.3）。**这与 v2 手册犯的是同一个错**，请以后按"运行次数 × 单次时长"重算，不要沿用上一版的总数。

## 2.6 【修正 5】weak / strong 两臂的差别不在 $p_{\text{rescue}}$ 上，相图轴要说清

v3.1 把 `H_post_weak`（仅原生报错回显）预期放在 TACA 左区、`H_post_strong`（三层规则拦截器）预期放在右区。**但两臂的差别是"诊断信息丰富度"，而定理的条件是 $p_{\text{rescue}}$（救援率）。**

**⇒ 这是一个真问题，也是一个真机会**：如果两臂的实测 $p_{\text{rescue}}$ 相近、却只有 strong 劫持，**那说明定理不完整——真正驱动劫持的是诊断丰富度而不是救援率**。

**⇒ 预检必须同时报两臂的 $p_{\text{rescue}}$**，并在 M0 明确回答：
- 若 weak 的 $p_{\text{rescue}}$ 显著低于 strong ⇒ 相图轴就是 $p_{\text{rescue}}$，定理成立；
- 若两者 $p_{\text{rescue}}$ 相近但只有 strong 劫持 ⇒ **定理需要补一个"诊断信息量"维度**（这是新发现，比原定理更强，但要如实写）。

## 2.7 【修正 6】Rule-Based Constraint Check 可能"替模型干活"，与 ERR 冲突

轨道 A 第三层"从问题中提取显式约束（`highest/top` → `ORDER BY … DESC LIMIT`、`average` → `AVG`）并拦截漏掉约束的 SQL"——**这已经很接近给答案**。

**⇒ 两条约束**：
1. **只报"违背了哪一类约束"，不给具体 SQL 片段**（例如返回 "your query is missing an ordering/limit constraint for a 'highest' question"，而不是 "add ORDER BY x DESC LIMIT 1"）；
2. **这一层必须能关掉**（做成开关），以便在 Phase 1 做"三层全开 vs 只开前两层"的消融——否则无法区分"劫持"与"脚手架替模型做了决策"。

## 2.8 两处待集群确认（我无法核实）

| # | 待确认 | 为什么重要 |
|---|---|---|
| **A** | **H100 80GB（gpuB）现在真的可用吗？** 我记录的旧信息是"gpuB 排队到 2027-01-02"。v3.1 的整个预算（Phase 1–3 都在 H100 上）建立在这个前提上 | 若不可用，Phase 1–3 全部要重排到 A6000/L20（4B LoRA 可跑，但 8B/Mistral 与 128 rollouts/step 需降配） |
| **B** | **BIRD Mini-Dev 的数据库文件是否随 HF 数据集一起提供？** BIRD 的 DB 是单独的大下载（train 约 10GB 级） | 轨道 A 的 Step-0 体检依赖它 |
| **C** | "PV-SQL" 是哪篇论文？v3.1 引用了它但没给 arXiv ID。**若是真实工作请补引用；若不是，请改称"我们设计的三层规则拦截器"** | 引用纪律（我曾因凭记忆编造引用付出代价） |

## 2.9 我核实过的 v3.1 文献引用

| arXiv | 实际标题 | 状态 |
|---|---|---|
| 2611.06483 | *What Does Multi-Turn RL Really Improve in LLM Agents?* | ✅ 摘要原话 "its strength **concentrates in error recovery** and long-horizon resilience" ⇒ **确立 error recovery 是多轮 agentic RL 的核心收益**，是"RGA 保留自救 vs CLEANER-SAAR 消除它"的最强外部背书 |
| 2609.08404 | *Environments as Scaffold*（FEEs） | ✅ 摘要原话 "**ensures the internalization of environmental guidance into policy weights**" + "identifies **intra-group feedback consistency as a critical boundary**" ⇒ **竞争性正面结果**，不能当"观察到退化"引用；我们的劫持主张必须解释"为什么他们能内化、我们会劫持" |
| 2601.15625 | *Robust Tool Use via Fission-GRPO: Learning to Recover from Execution Errors* | ✅ **直接竞品**（失败轨迹 + 诊断反馈 → 裂变重采样；BFCL v4 上 Qwen3-8B ERR +5.7pp），已排进 Phase 2 基线 |
| 2601.15141 / 2611.11330 / 2607.21419 / 2609.04518 / 2608.17393 / 2607.21557 / 2610.29458 | CLEANER / TACA / PATS / MHRL / LEGO-RL / OpenForge RL / Harness Scaling | ✅ 全部核实存在（我从 PDF 首页核对了 ID） |

---

# 第三部分：Phase 0 确定性执行清单（**M0 是生死门**）

## 3.1 第 0 步：0 GPU 准备

| # | 任务 | 产出 |
|---|---|---|
| **P0-1** | **确认 H100 80GB 可用性**（§2.8-A） | 决定 Phase 1–3 的卡型与预算 |
| **P0-2** | `git clone` 到 `third_party/`：<br>`https://github.com/Tianshi-Xu/Open-CLEANER`<br>`https://github.com/tmlr-group/TACA` | 精读 SAAR 回滚 + RadixAttention 重算、70/30 混合、Appendix C 崩溃设置；TACA 的 $C_{\text{tool}}$ 统计脚本与 `kl=0` 配方 |
| **P0-3** | 下载数据：**BIRD Mini-Dev 500 题**（+ 确认 DB 文件，§2.8-B）、**MBPP+（EvalPlus，378 题）**、**KodCode**（按难度筛 2000–3000 题带多条单测） | 数据就绪 |
| **P0-4** | 澄清 "PV-SQL" 引用（§2.8-C） | 引用纪律 |
| **P0-5** | 补 TACA 附录 Table 6 的原文核对（v3.1 引"MATH+Python 下错误轨迹重试率 31.4% vs 12.1%"等） | 该数据用于解释 MATH 为何在左区，需核实 |

## 3.2 第 1 步：双轨 Step-0 真实体检（A6000/L20，~3–4 GPU·h）

**规格（不可缩水）**：
- 模型 `Qwen3-4B-Instruct-2507`，**`temperature = 1.0`**
- **$N=80$ 题 × $G=4$ = 320 条轨迹**（**严禁 $G=1$**）
- 每轨 4 档：`H0` / `H_pre` / `H_post_weak` / `H_post_strong`

### 3.2.1 轨道 A：BIRD-SQL + 三层规则拦截器

| 层 | 做什么 | **约束** |
|---|---|---|
| Syntax Check | 执行前 `EXPLAIN` 拦截语法/表名/列名错，返回**具体出错列名 + 该表的真实字段列表** | — |
| Execution Check | 拦截运行时异常或**返回空集/全 NULL**，提示检查过滤条件值格式 | — |
| **Rule-Based Constraint Check** | 从问题提取显式约束（`highest/top`→排序+限制、`average`→聚合、`distinct`→去重），拦截漏约束的 SQL | **只报"违背哪一类约束"，不给 SQL 片段；且必须可关**（§2.7） |

- `H_post_weak` = **仅回显 SQLite 原始报错**（不给额外诊断）
- `H_pre` = system prompt 给**通用** SQL 编写与约束检查规范（不针对具体错误）

### 3.2.2 轨道 B：MBPP+ / KodCode + 公开单测 & Linter 门禁

- 提交前自动跑 **AST/语法检查 + 2 条公开单测**；失败则拦截提交，返回**具体 failing assertion + traceback**，逼模型重写（$K\le3$）
- 通过则放行，由**隐藏边界单测**判定终局 $R\in\{0,1\}$
- **天然三路互斥**：一次全过（good）/ 挂公开单测被拦重写（caught）/ 过公开单测却挂隐藏边界（silent）
- `H_pre` = 把同一份检查清单放进初始 prompt，关闭提交前门禁

## 3.3 必须落盘并汇报的 7 个指标（**按单题组内统计**）

1. 整体通过率 $R$；
2. **有效混合组占比**（$0<\bar R_G(x)<1$ 的题目比例，须 **≥35%**；**必须写明 $G$**，§2.4）；
3. 拦截触发率 $q_{\text{err}}$（须 **≥15%**）；
4. **$p_{\text{rescue}}$ 与 $p_{\text{clean}}$，各附 95% Wilson CI**；
5. **差值 $p_{\text{rescue}}-p_{\text{clean}}$ 及其 CI 下界**；
6. **$\bar m_{\text{err}}^+$、$\bar m_{\text{err}}^-$ 与实测 $C_{\text{hijack}}$**（期望 weak 为负、strong 为正）；
7. **Step-0 推理期强弱关系**：$R(H_{\text{post}}^{\text{strong}})>R(H_{\text{pre}})\ge R(H_0)$。

**外加两条（我的补充）**：
8. **weak 与 strong 两臂各自的 $p_{\text{rescue}}$**（§2.6，回答"相图轴是救援率还是诊断丰富度"）；
9. **耦合检验**：$P(\text{其余维度对}\mid\text{被拦过})$ vs $P(\text{其余维度对}\mid\text{没被拦})$——**这是机制的核心**，因为我的推广引理表明"钩子只修被抓维度、其余独立"时 $p_{\text{rescue}}=qm\le m=p_{\text{clean}}$ 恒成立。**若耦合不存在，两条轨道都会失败。**

## 3.4 🚩 M0 的 Go / No-Go

**Go（全部满足才开训）**：
- 至少一条轨道的 `H_post_strong` 满足：**$p_{\text{rescue}}-p_{\text{clean}}\ge+10\text{pp}$ 且 CI 下界 > 0**（§2.3 收紧）、**$C_{\text{hijack}}>0$**、有效混合组 **≥35%**、$q_{\text{err}}$ **≥15%**；
- 且 $R(H_{\text{post}}^{\text{strong}})>R(H_{\text{pre}})\ge R(H_0)$。

**No-Go（立刻停机汇报，不要私自开训、不要退回自造合成题）**：
- 两条轨道的 `H_post_strong` **都**出现 $p_{\text{rescue}}\le p_{\text{clean}}$ 或 $C_{\text{hijack}}\le0$；
- 或有效混合组 <25% / $q_{\text{err}}$<10%。

**⚠️ 我对 No-Go 的预判（供集群有心理准备）**：轨道 B 的"看到失败断言 → 意识到边界用例这一类没处理"是**耦合**的一种可能，但**没有证据保证它成立**；轨道 A 的第三层规则检查更可能制造耦合（它抓的是语义错而非语法错），但也可能因"替模型干活"而污染 ERR。**M0 的第 9 项指标就是为了提前测出这件事。**

---

# 第四部分：Phase 1–3 概要（M0 通过后执行）

## 4.1 Phase 1（M1，主结果，单卡 H100，30–40 GPU·h）

**配置（不缩水）**：`prompts_per_step=16`、**`G=8`（128 条轨迹/步）**、120–150 步、`max_model_len=16k`（保留完整多轮历史）、`lr=2e-6`、clip `(0.20,0.28)`、**`kl_coef=0.0` 主跑并附 `0.01` 消融**、bf16 + **LoRA r=32 α=64 all-linear**（若 H100 显存/速度允许，**优先全参数 GRPO**，堵死"LoRA 容量受限"的挑刺）。

**8 臂**：
1. `Bare GRPO`（$H_0$）
2. `Proactive GRPO`（$H_{\text{pre}}$）
3. `Reactive GRPO (Weak)`（$H_{\text{post}}^{\text{weak}}$，验证左区 TACA 现象）
4. `Reactive GRPO (Strong)`（$H_{\text{post}}^{\text{strong}}$，验证右区劫持：**带壳涨、FAIR 反升、脱壳裸分跌**）
5. `Reactive + Filter`（丢弃含拦截的轨迹——平凡基线）
6. `Reactive + CLEANER (SAAR)`（参考 Open-CLEANER 实现，回滚删错步）
7. `Reactive + RGA-Zero`（整个被拦截 turn 置 $A'=0$）
8. `Reactive + RGA-Mask`（整个被拦截 turn 置 $A'=\min(A,0)$）

**+ 消融**：`kl=0` vs `kl=0.01`；`full-turn` vs `action-only`（回应 CLEANER Appendix C）；**三层规则检查全开 vs 只开前两层**（§2.7）。

**注**：**RGA-Flip 被略去**（8 臂已满）。Zero 与 Mask 已覆盖"中性"与"温和负偏置"两端；**若 Phase 1 显示 Mask 明显优于 Zero，再补 Flip 补齐强惩罚端**。

**评测**：每 20 步在全量独立测试集上用 A6000/L20 测 FAIR / $R_{\text{bare}}$ / $R_{\text{scaff}}$ / ERR。

## 4.2 Phase 2（M2，跨环境，20–28 GPU·h）

- 第二真实基准跑核心 5 臂（Proactive / Reactive Strong / Filter / CLEANER-SAAR / RGA）
- **补 Fission-GRPO 风格基线**（直接竞品，ERR 头对头）
- **AppWorld 4B 左区锚点（0 GPU）**：用已有实测 $p_{\text{rescue}}=1.2\%\ll\bar R_G$ 画真实世界双相图左区

## 4.3 Phase 3（M3，收尾，**实际 68–104 GPU·h**，见 §2.5）

- 跨规模 `Qwen3-8B`、跨族 `Mistral-7B-Instruct-v0.3`，各跑核心 4 臂
- 核心 4 臂补齐 3 seed，报 `mean ± SD` + 配对 McNemar / 聚类 bootstrap CI

---

# 第五部分：纪律、红线与预算

## 5.1 工程红线

1. **逐轨迹逐 turn 落盘**：`hook_triggered` / `turn_reward` / `advantage` / `token_count` / `m_err`——**本项目多条最强结论来自 0 GPU 二次分析**。
2. **路径隔离**：统一放 `runs/hijack_rl/`，**不复用旧 slurm 的硬编码路径**（旧脚本有 `MSH_STUDENT` 缺失 → 静默用错模型的先例）。
3. **配对统计**：统一 McNemar / 配对置换 / 聚类 bootstrap，**不只报单次均值差**。
4. **诚实止损**：门未过不提交训练；预检失败如实汇报、**不改环境凑结果**。
5. **$p_{\text{rescue}}$ 必须实测，不许用 $q$ 代替**（$p_{\text{rescue}}\approx q\times P(\text{看到提示能修好})$）。
6. **跨模型 warm-start 来源必须写明**；**Phase 3 建议直接从 base instruct 训**，绕开我们 8B warm-start 用 4B 数据的污染问题。
7. **不要用 H100 做 debug**（A6000/L20 做脚本调试、烟测、Step-0、独立评测）。

## 5.2 红灯熔断线（触发任一条立刻停机汇报）

1. **未进入劫持区**：Step-0 中 `H_post_strong` 的 $C_{\text{hijack}}\le0$ 或 $p_{\text{rescue}}\le p_{\text{clean}}$（**或差值 CI 下界 ≤0**，§2.3）。
2. **梯度枯竭**：有效混合组 <25% 或 $q_{\text{err}}$<10%。
3. **训练崩溃**：输出乱码/复读、平均轮数塌陷至 ≈1、或 `rollout-train` logprob Pearson $r<0.95$。
4. **核心现象未出现**：Phase 1 `Reactive GRPO (Strong)` 跑完 120 步后 **FAIR 持续下降且 $R_{\text{bare}}$ 持平或高于 `Proactive GRPO`**。
5. **【我新增】耦合不存在**：$P(\text{其余维度对}\mid\text{被拦过})\le P(\text{其余维度对}\mid\text{没被拦})$ ⇒ 按推广引理，**劫持区在结构上不可达**，两条轨道都会失败，必须停下来重新设计任务。

## 5.3 预算与取舍（**Phase 3 已按 §2.5 重算**）

**总计 ≈120–175 GPU·h**（Phase 0 3–4 / Phase 1 30–40 / Phase 2 20–28 / Phase 3 68–104）。

若紧张，**从下往上砍**：
1. **Phase 3 的跨族 Mistral**（省 ~30–40h）
2. **Phase 2 的第二基准**（省 ~15–20h）——但会失去跨环境证据
3. **Phase 3 的 3-seed 降到 2-seed**（省 ~14–20h）——**统计严谨性打折，谨慎**
4. **Phase 1 的 `kl=0.01` 与 `action-only` 消融**（省 ~7–10h）
5. **不建议砍**：Phase 0（M0 生死门）、Phase 1 的 8 臂主实验、§2.7 的"三层开关"消融、§3.3 的第 8/9 项指标

---

# 第六部分：请回复

1. **P0-1**（0 GPU，最高）：**H100 80GB 是否真的可用**——Phase 1–3 的整个预算建立在此；
2. **P0-3**（0 GPU）：BIRD Mini-Dev 的 **DB 文件是否随数据集提供**、体积多大；
3. **P0-4**（0 GPU）：**"PV-SQL" 的 arXiv ID**（若是真实工作）或确认改称"我们设计的三层规则拦截器"；
4. **是否接受 §2.3 的 M0 Go 条件收紧**（$p_{\text{rescue}}-p_{\text{clean}}\ge+10\text{pp}$ 且 CI 下界 >0，而不是仅 $C_{\text{hijack}}>0$）；
5. **是否接受 §2.6 的"两臂都报 $p_{\text{rescue}}$"与 §3.3 的第 9 项耦合检验**——这两条决定我们是"验证定理"还是"发现定理不完整"；
6. **是否接受 §2.7 的"第三层规则检查可关 + 不给 SQL 片段"**；
7. **确认 §5.3 的取舍顺序**。

**关键判断**：v3.1 的方向**是对的**——放弃自造玩具题、转向真实开源基准，是解决"外部效度 + 审稿人可信度 + 统计功效"三个问题的正确做法，而且它采纳了我推导的"必须允许 $H_{\text{post}}$ 更具体"这条原则。

**但 M0 仍是生死门**：我们已经在环境设计上失败过四次（AppWorld / MATH / 合成 v1–v4 / 自造 SQL），每一次都是**在花掉训练算力之前**被分析或预检拦下的。**这一次的 §3.3 第 9 项（耦合检验）是我认为最关键的一项**——我的推广引理表明，若钩子的反馈不能改善"其余维度"，则 $p_{\text{rescue}}\le p_{\text{clean}}$ 恒成立，两条轨道都会失败。**先把这一项测出来，再谈训练。**
