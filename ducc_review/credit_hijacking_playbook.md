# 论文新方向完整研究与实验执行手册：反应式脚手架在 Agentic RL 中的“功劳劫持”悖论（v2 修订版）

> **文档性质**：面向科研执行 Agent 的**唯一权威指导手册**（Research Spec & Execution Playbook）。\
> **目标会议**：ICLR / ICML / NeurIPS 主会（Analysis + Principled Method，对标 *Learning Dynamics of LLM Finetuning*, ICLR 2025 与 *TACA*, NeurIPS 2026 的学术品味）。\
> **v2 核心修订（吸纳 Agent 自查反馈）**：
>
> 1. **修复 Phase 1 红灯 #1**：AppWorld 4B 旧 auth 拦截器实测 $p_{\text{rescue}} \approx 1.2\% \ll \bar{R}_G \approx 7\text{--}10\%$，处于 TACA 负信用区而非功劳劫持区。现将其保留为**双相图左区（TACA 区）真实对照点**，并将满足 $p_{\text{rescue}} > \bar{R}_G$ 的 **MATH-Python + 反应式诊断钩子** 提级为 Phase 1 主实验（AppWorld 则在 Step-0 核验 8B 或高恢复子集后再定）。
> 2. **强化与 CLEANER 的三大硬差异化 + 全-turn 门控纪律**：聚焦“设计旋钮悖论”、“报错自救的正面学术分歧”与“双相图”；吸取 CLEANER Appendix C 崩溃教训，强制对\*\*整个被拦截 turn（思考 + 动作）\*\*施加门控。
> 3. **补齐完整优势谱系与平凡基线**：明确 `RGA-Mask` 是净负偏置，补齐严格中性的 **`RGA-Zero`（统一为 `Turn-Level Loss-Mask`，避免重复跑）**，并补齐 **`Filter`（整条含拦截轨迹丢弃）** 平凡基线。
> 4. **强制汇报与噪声分级管控**：每个阶段在 **🚩 汇报节点（M1–M4）** 暂停汇报，严格执行 §6 的绿/黄/红灯熔断协议。

---

## 1. 新 Idea 核心内容与顶会级叙事（Storytelling）

### 1.1 标题候选

1. ***When Safety Nets Teach Agents to Fall: Credit Hijacking by Reactive Harnesses in Agentic Reinforcement Learning***（首选，极强画面感与反直觉张力）
2. ***Proactive vs. Reactive Harnesses in Agentic RL: How Runtime Rescue Hooks Hijack Outcome Credit***

### 1.2 一句话核心 Claim

> 在结果奖励强化学习（GRPO / RFT）中，同样能在推理期大幅提升通过率的两类脚手架——**事前预防型（$H_{\text{pre}}$）与**事后反应式兜底型（$H_{\text{post}}$）——在训练期会产生截然相反的动力学：**推理期帮助越大的反应式脚手架，训练期对裸模型的伤害越深**。当 $H_{\text{post}}$ 的拦截兜底成功率 $p_{\text{rescue}}$ 高于组平均奖励 $\bar{R}_G$ 时，GRPO 会给**触发拦截的错误动作**分配严格为正的期望优势（**功劳劫持 / Credit Hijacking**），主动教会模型“先犯错、把脏活外包给脚手架”，导致**带壳分数越刷越高、首次犯错率反升、脱壳裸模型越训越差**；而只需一行代码——**Rescue-Gated Advantage（RGA）**——对整个被拦截 turn 截断伪正信用、同时保留真实上下文与后续修复步的正信用，即可在\*\*一次做对能力（Zero-Shot Competence）**与**报错自救能力（Error Recovery）\*\*上实现双赢。

### 1.3 核心数学机制（3 行定理 + 双相图）

设任务 $x$ 在 GRPO 中采样 $G$ 条轨迹 $\{\tau_1, \dots, \tau_G\}$，二值结果奖励 $R_i \in \{0, 1\}$，组均值 $\bar{R}_G = \frac{1}{G}\sum_{i=1}^G R_i$，组标准差 $\sigma_G$，轨迹级优势 $A_i = \frac{R_i - \bar{R}_G}{\sigma_G + \epsilon}$。

考虑状态 $s_t$ 下策略发出一个**错误动作** $a_t^{\text{err}}$，触发了反应式脚手架 $H_{\text{post}}$（如 `BeforeActionHook` 拦截并返回修复提示 / 自动重试中间件），随后策略从报错中恢复并最终完成任务的条件概率记为：

$$
p_{\text{rescue}}(s_t, a_t^{\text{err}}; H_{\text{post}}) \triangleq \mathbb{P}\big(R(\tau) = 1 \mid s_t, a_t^{\text{err}}, H_{\text{post}}\big)
$$

#### 定理 1（功劳劫持条件 / Credit Hijacking Condition）

在标准结果奖励 GRPO 下，被 $H_{\text{post}}$ 拦截的错误动作 $a_t^{\text{err}}$ 所获得的**期望优势**为：

$$
\mathbb{E}\big[A \mid s_t, a_t^{\text{err}}, H_{\text{post}}\big] = \frac{p_{\text{rescue}}(s_t, a_t^{\text{err}}; H_{\text{post}}) - \bar{R}_G}{\sigma_G + \epsilon}
$$

因此，**当且仅当 $p_{\text{rescue}} > \bar{R}_G$ 时**：

1. 错误动作 $a_t^{\text{err}}$ 获得的期望策略梯度严格为正：$\mathbb{E}[A \cdot \nabla_\theta \log \pi_\theta(a_t^{\text{err}} \mid s_t)] > 0$；
2. 反应式脚手架 $H_{\text{post}}$ 越强（$p_{\text{rescue}}$ 越高），对错误动作的正向强化越强；
3. 模型产生**脚手架依赖 / 习得性无助（Scaffold Offloading）**：带壳通过率 $R(\pi_\theta, H_{\text{post}})$ 上升，但\*\*首次犯错触发拦截率（FAIR）\*\*随训练步数不降反升，**脱壳裸模型通过率 $R(\pi_\theta, H_0)$ 停滞甚至低于裸训基线**。

#### 双相图（与 NeurIPS 2026 *TACA* 形成完整理论镜像）

* **弱兜底区（$p_{\text{rescue}} < \bar{R}_G$）**：报错重试大多仍然失败 $\Rightarrow$ 失败轨迹包含更多工具调用词元 $\Rightarrow$ 落入 **TACA 区域**（总工具信用 $C_{\text{tool}} < 0$，模型不敢调工具）。*注：我们此前在 AppWorld 4B 上测到的旧 auth 拦截器（$p_{\text{rescue}} \approx 1.2\% < \bar{R}_G \approx 7\text{--}10\%$）恰好落在此区，可作为真实世界负对照点。*
* **强兜底区（$p_{\text{rescue}} > \bar{R}_G$）**：生产级 Harness 的拦截/重试钩子非常有效，报错后大概率能救活 $\Rightarrow$ 落入**本文的功劳劫持区域**（错误动作获得伪正信用 $C_{\text{err}} > 0$，模型学会“躺平犯错等壳救”，脱壳能力退化）。

### 1.4 完整优势门控谱系（RGA 家族）与全-Turn 门控纪律

利用 Harness 运行时天然产生的布尔日志 `intercepted[i, t] ∈ {True, False}`，对\*\*整个被拦截的 turn $t$（包含该 turn 的推理 CoT 与动作 token，严禁只 mask 动作 token）\*\*施加门控：

> **⚠️ 全-Turn 门控纪律（吸取 CLEANER Appendix C 教训）**：CLEANER 附录 C 发现只对错误工具调用 token 施加负惩罚、却保留前面错误推理 CoT 会导致思考-动作割裂与后期训练崩溃。因此本实验所有 RGA 变体**必须作用于整个被拦截 turn**（并在 Phase 2 中加测 `full-turn` vs `action-only` 消融直接回应 CLEANER）。

为了系统区分“单纯截断伪正信用”与“显式施加负惩罚”，构造完整的四档优势谱系：

| 变体 | 被拦截 turn $t$ 的优势 $A'_{i,t}$ | 犯错步期望优势 $\mathbb{E}[A' \mid a_t^{\text{err}}]$ | 物理含义与实现口径 |
| :--- | :--- | :--- | :--- |
| **1. Vanilla GRPO** | $A_i$ | $\frac{p_{\text{rescue}} - \bar{R}_G}{\sigma_G} > 0$ | **功劳劫持区**：救活时错误奖励犯错步 |
| **2. RGA-Zero (`Turn Loss-Mask`)** | $0$（无论 $A_i$ 正负） | **$0$（严格中性）** | **纯信用截断**：策略梯度项与 `Turn-Level Loss-Mask` 数学等价（实现时统一记录是否同时 mask KL 项与 token 分母 $N$，**不重复跑两遍**） |
| **3. RGA-Mask** | $\min(A_i, 0)$ | $(1 - p_{\text{rescue}}) A^- < 0$ | **非对称温和负偏置**：救活不奖（$A>0 \to 0$），没救活照罚（$A<0$ 不变） |
| **4. RGA-Flip** | \$-\\alpha | A_i | \$（若 $A_i>0$），否则 $A_i$ |

*注：以上所有 RGA 变体对**紧随其后的成功修复 turn $t+1$**（`intercepted[i, t+1] == False`）均**完整保留 $A_i > 0$** 且**不篡改历史上下文**（完全 on-policy）。*

---

## 2. 相关工作深度分析与精准防撞车矩阵

| 相关工作 | 核心做法与发现 | 与本文的硬核差异化（审稿人防守三支柱） |
| :--- | :--- | :--- |
| **CLEANER** (`2601.15141`, ICLR'26 SPOT Workshop) | 指出结果奖励 RL 中出错代码 $c_{\text{err}}$ 和修复代码 $c_{\text{corr}}$ 共享正优势（*"erroneous actions are inadvertently reinforced alongside successful outcomes"*）。提出 **SAAR**：回滚并**删掉错步**，把修复步硬拼到原始历史里；且明写目标是 *"internalize correct reasoning patterns rather than error-recovery loops"*（但在 7B 上被迫手工 70%/30% 混合以防自救能力崩盘）。 | **三大不可替代的差异化支柱**：<br>1. **设计旋钮悖论**：CLEANER 的 $p_{\text{rescue}}$ 是被动环境自纠正的副产品；本文把 $H_{\text{post}}$ 作为**主动脚手架设计旋钮**，揭示“推理期帮助越大的反应式脚手架，训练期对裸模型伤害越深”（对比等强度 $H_{\text{pre}}$ vs $H_{\text{post}}$）。<br>2. **对“报错自救”的正面学术分歧**：CLEANER 把报错自救当成要消除的噪声；本文主张**既要一次做对（Zero-Shot），也要保留报错自救（Error Recovery）**，证明 RGA 在二维前沿上全面支配 SAAR，且零额外 rollout / RadixAttention 重算开销。<br>3. **精确相变条件 + TACA 双相图**：给出 $p_{\text{rescue}} \gtrless \bar{R}_G$ 的理论边界，并用全-turn 门控解释 CLEANER Appendix C 的崩溃原因。 |
| **TACA** (`2611.11330`, NeurIPS 2026) | 发现 MT-GRPO 中失败轨迹重试多导致工具词元占比高，产生\*\*负工具信用（$C_{\text{tool}} < 0$）\*\*导致工具能力崩溃。 | **完美镜像互补**：TACA 刻画“重试救不活（$p_{\text{rescue}} < \bar{R}_G$）”的负信用抑制；本文刻画强反应式 Harness 下“重试救得活（$p_{\text{rescue}} > \bar{R}_G$）”的伪正信用劫持。 |
| **PATS** (`2607.21419`, AAAI 2027) | 指出推理期有效的文本技能在训练期可能损害学习，提出动态增删的文本提示脚手架。 | **机制正交**：PATS 研究**事前文本提示（$H_{\text{pre}}$）导致的组内方差 $\sigma_r$ 坍缩；本文研究**事后运行时拦截/重试钩子（$H_{\text{post}}$）**导致的步级信用**符号反转。 |
| **MHRL** (`2609.04518`) / **LEGO-RL** (`2608.17393`) / **OpenForge-RL** (`2607.21557`) / **Harness Scaling** (`2610.29458`) | 2026 年 Harness-Native RL 基础设施与多壳泛化工作；LEGO-RL 与 OpenForge-RL 均报告 RL 后 Error Recovery 依然最弱。 | **直接靶子与痛点背书**：它们把生产 Harness 当作中性黑盒；本文揭示黑盒内部的反应式钩子正在暗中毒化步级信用，且 RGA 可零改造接入其 proxy 日志。 |

---

## 3. 现有项目资产复用映射与硬件适配

1. **核心模型（均已本地下载）**：
   * `Qwen3-4B-Instruct-2507`（Phase 0 合成环境 & Phase 1 MATH-Python 主模型）；
   * `model/Qwen3-4B-theta0-merged`（AppWorld 专用，**严禁误用 raw base**）；
   * `Qwen3-8B`、`Mistral-7B-Instruct-v0.3`（Phase 2/3 跨规模与跨族验证）。
2. **现成代码模块**：
   * `msh/harness.py`（`BeforeActionHook`）、`msh/agent.py`、`msh/synthetic.py`、`msh/backends.py`、`msh/stats.py`。
3. **硬件与训练配置（1–2× A6000 48GB / L20，避开 `gpuB`）**：
   * **LoRA GRPO**：`r=16, alpha=32`，`bf16` + `gradient_checkpointing=True`，`G=8`，`prompts_per_step=8`，`micro_batch_size=1` + 梯度累积，`lr=2e-6`，`kl_coef=0.01`，clip `(0.20, 0.28)`。
4. **四大高信噪比核心指标**：
   1. **First-Attempt Interception Rate (FAIR $\downarrow$)**：首次尝试触发 $H_{\text{post}}$ 拦截的比例（极低噪声，直接测脚手架依赖）；
   2. **Bare-Model Pass Rate ($R_{\text{bare}} \uparrow$)**：拆掉 $H_{\text{post}}$ 后的裸模型通过率；
   3. **Scaffolded Pass Rate ($R_{\text{scaff}} \uparrow$)**：保留 $H_{\text{post}}$ 时的带壳通过率；
   4. **Error-Recovery Rate (ERR $\uparrow$)**：测试时人为注入一次报错/拦截，下一轮成功自救的比例（一刀切开 RGA 与 CLEANER-SAAR）。

---

## 4. 完整分阶段实验执行计划（含强制汇报节点）

### Phase 0（Day 1–2，约 8–10 GPU·h）：可控合成多步工具环境 Go/No-Go 生死验证

**目的**：在 100% 确定性、零噪声的合成环境里，无混淆地验证**定理 1 相变曲线**、\*\*RGA 完整优势谱系（Zero / Mask / Flip）\*\*以及 **`Filter` / `SAAR` 基线对比**。

* **数据集与环境**（基于 `msh/synthetic.py` 扩展）：
  * 2–3 步确定性 API 工具调用任务（200 训练 / 100 留出测试，实体完全 disjoint）。
  * 构造 $H_0$（裸环境）、$H_{\text{pre}}$（事前规则提示）、$H_{\text{post}}(q)$（事后拦截+精确提示，可控恢复概率 $q \in \{0.2, 0.85, 1.0\}$）。
* **模型**：`Qwen3-4B-Instruct-2507`（LoRA GRPO，80 步/组）。
* **完整对比臂（7 组，单卡 A6000 约 1–1.5h/组）**：
  1. `Bare GRPO`（$H_0$）
  2. `Proactive GRPO`（$H_{\text{pre}}$，推理期通过率对齐 $H_{\text{post}}(0.85)$）
  3. `Reactive GRPO` × 3 档：$q \in \{0.2, 0.85, 1.0\}$（验证 TACA 弱兜底区 vs 功劳劫持强兜底区的双相图）
  4. `Reactive + Filter`（$q=1.0$，含拦截的轨迹整条丢出 batch —— **平凡基线**）
  5. `Reactive + CLEANER-SAAR`（$q=1.0$，删掉犯错步重拼）
  6. `Reactive + RGA-Zero (Turn Loss-Mask)`（$q=1.0$，拦截 turn $A'=0$，严格中性）
  7. `Reactive + RGA-Mask`（$q=1.0$，拦截 turn $A'=\min(A, 0)$，温和负偏置） *(可选加测 `RGA-Flip` $\alpha=0.25$ 补齐强惩罚端)*
* **事前写死的 Go/No-Go 通过线**：
  * **Go 1（现象成立）**：$q=1.0$ 下 `Reactive GRPO` 的 FAIR 上升或居高不下，且 $R_{\text{bare}}$ 显著低于 `Proactive GRPO`（$\ge 10\text{pp}$）；
  * **Go 2（RGA 优势成立）**：`RGA-Zero` 或 `RGA-Mask` 将 FAIR 压低且 $R_{\text{bare}}$ 反超 `Reactive GRPO` $\ge 15\text{pp}$；同时在 ERR（自救率）上显著高于 `CLEANER-SAAR`，在 $R_{\text{bare}}$ 与收敛速度上优于 `Filter`。

> ### 🚩 汇报节点 M1（Phase 0 结束，预计消耗 8–10 GPU·h）
>
> **Agent 必须在此暂停并汇报**：
>
> 1. 7 组臂的动态曲线数据（Step 0/20/40/60/80 的 $R_{\text{scaff}}$、$R_{\text{bare}}$、FAIR、ERR）；
> 2. $q \in \{0.2, 0.85, 1.0\}$ 双相图核验（实测 $p_{\text{rescue}} - \bar{R}_G$ 与犯错步平均优势符号）；
> 3. `RGA-Zero` vs `RGA-Mask` vs `Filter` vs `CLEANER-SAAR` 的四方对比与 §6 噪声审计；等待审阅确认 Go/No-Go 后再进 Phase 1。

---

### Phase 1（Day 3–5，约 18–22 GPU·h）：真实主基准 MATH + Python 反应式诊断钩子（直接对标 CLEANER & TACA）

**目的**：避开 AppWorld 4B 的红灯 #1（$p_{\text{rescue}} \approx 1.2\%$），在确定性极强、零环境噪声、且 $p_{\text{rescue}} > \bar{R}_G$ 稳定成立的真实代码推理基准上，完成全套主实验与消融。

* **数据集**：训练集 `MATH`（Level 3–5，2,000 题，直接复用 TACA §5.1 设置）；测试集 `MATH500` + `AMC23`（共 540 题，确定性数学验证）。
* **模型**：`Qwen3-4B-Instruct-2507`（LoRA GRPO，100–120 步）。
* **反应式 Harness ($H_{\text{post}}$)**：在 Python 执行器前挂载确定性静态+运行时诊断钩子（拦截未导入库 `sympy/math`、语法错误、未 `print` 输出、常见类型/边界报错，返回精准修复提示并允许重试，$K_{\text{retry}} \le 3$）。
  * *Step-0 强制预检（0.5 GPU·h）*：先在 100 题抽样上测 $R(\theta_0, H_0)$、$R(\theta_0, H_{\text{post}})$ 与 $p_{\text{rescue}}$，**确认 $p_{\text{rescue}} > \bar{R}_G$ 且拦截触发率 $\ge 15\%$ 后再启动训练**。
* **完整 7 臂对照**：
  1. `Bare GRPO`（$H_0$）
  2. `Proactive GRPO`（$H_{\text{pre}}$，推理期通过率对齐 $H_{\text{post}}$）
  3. `Reactive GRPO`（$H_{\text{post}}$）
  4. `Reactive + Filter`（丢弃含拦截轨迹）
  5. `Reactive + TACA (Advantage Projection)`（验证 TACA 在强兜底区无法解决伪正信用劫持）
  6. `Reactive + CLEANER (SAAR)`（含 70/30 混合对照）
  7. `Reactive + RGA`（跑 Phase 0 胜出的 `RGA-Zero` 与 `RGA-Mask`，并加测 `full-turn` vs `action-only` 消融回应 CLEANER Appendix C）

> ### 🚩 汇报节点 M2（Phase 1 结束，预计累计 26–32 GPU·h）
>
> **Agent 必须在此暂停并汇报**：
>
> 1. Step-0 预检表（$p_{\text{rescue}}$ vs $\bar{R}_G$、触发率、$H_{\text{pre}}$ 对齐度）；
> 2. MATH500 + AMC23 7 臂完整主表（$R_{\text{bare}}$、$R_{\text{scaff}}$、FAIR、ERR 及配对检验 p 值）；
> 3. \*\*帕累托前沿图（Zero-Shot $R_{\text{bare}}$ vs. Error-Recovery ERR）\*\*与 `full-turn` vs `action-only` 消融结果；
> 4. §6 噪声审计，等待审阅确认后进入 Phase 2。

---

### Phase 2（Day 6–8，约 12–16 GPU·h）：多轮工具代理验证（AppWorld 8B / 高恢复子集 + 双相图左区对照）

**目的**：将结论从代码数学推理扩展到多步 API 工具调用代理，并利用现有 AppWorld 资产补齐**双相图左右两区的真实世界对照**。

* **Step-0 双轨快速预检（1 GPU·h，决定主跑哪条）**：
  * **轨道 A（AppWorld + `Qwen3-8B` 或 4B 高恢复子集）**：在 AppWorld 上用 `BeforeActionHook`（auth + 参数校验拦截器）测 `Qwen3-8B`（或 4B 去掉多步提前收尾难题后的子集）的 $p_{\text{rescue}}$ 与 $\bar{R}_G$。若满足 $p_{\text{rescue}} > \bar{R}_G$，则跑核心 4 臂（`Reactive GRPO`、`Filter`、`CLEANER-SAAR`、`RGA`）。
  * **轨道 B（备选：BFCL v3 Multi-Turn + Schema 校验钩子）**：若 AppWorld 8B 仍不满足 $p_{\text{rescue}} > \bar{R}_G$，立刻切 BFCL v3 Multi-Turn（严禁在红灯 #1 下硬跑 AppWorld）。
* **双相图左区真实对照点（约 3–4 GPU·h）**：
  * 在 AppWorld 4B 旧 auth 拦截器（已知 $p_{\text{rescue}} \approx 1.2\% < \bar{R}_G$）上跑一组短程 `Reactive GRPO`（40 步），验证其 FAIR **不会上升**（而是表现为 TACA 负信用特征），与 Phase 1/2 强兜底区形成真实世界的双相图对照！

> ### 🚩 汇报节点 M3（Phase 2 结束，预计累计 38–48 GPU·h）
>
> **Agent 必须在此暂停并汇报**：
>
> 1. 轨道 A/B Step-0 预检决策与多步工具代理 4 臂主表；
> 2. 真实世界双相图对照（AppWorld 4B 弱兜底区 vs 强兜底区）与 §6 噪声审计；
> 3. 确认是否进入 Phase 3 跨模型与多 Seed 收尾。

---

### Phase 3（Day 9–12，约 15–20 GPU·h）：跨模型规模/家族验证 + 3-Seed 统计收尾

1. **跨规模与跨族验证**（在 Phase 0 合成环境 + Phase 1 MATH-Python 上跑）：
   * **跨规模**：`Qwen3-8B`（LoRA GRPO，2× A6000 48GB）；
   * **跨家族**：`Mistral-7B-Instruct-v0.3`（LoRA GRPO）。
2. **多 Seed 统计严谨性**：
   * 在 Phase 1 核心 4 臂（`Reactive GRPO`、`Filter`、`CLEANER-SAAR`、`RGA`）补齐 **3 个随机种子**，报 `mean ± SD` 与配对检验 $p$ 值。
3. **0 GPU 机制深挖**：
   * 从落盘日志统计每步 `C_err`（被拦截犯错步累计正优势）与 `C_rec`（成功修复步累计正优势），绘制定理 1 的梯度符号演化图。

> ### 🚩 汇报节点 M4（Phase 3 结束，论文定稿前最终审计）
>
> 汇总全套跨模型 × 跨环境主表、3-seed 统计检验与 Figure 1–5，启动论文正文撰写。

---

## 5. 给执行 Agent 的汇报模板与工程红线

### 5.1 强制汇报模板（M1–M4 每次汇报必须包含）

```markdown
## 汇报节点 [M1/M2/M3/M4] 实验进展报告
- **累计消耗算力**：XX GPU·h（卡型：A6000/L20）
- **核心数据表**：[每臂的 R_scaff, R_bare, FAIR, ERR, 有效 n, 95% CI / p值]
- **定理 1 核验**：实测 p_rescue = ?, 组均值 R_bar = ?, 犯错步平均优势 A_err = ?, 零方差组占比 = ?%
- **§6 噪声与匹配度审计**：
  - 🟢 绿灯项（已容忍）：...
  - 🟡 黄灯项（已采取缓解措施及效果）：...
  - 🔴 红灯项（是否触发熔断，需讨论解决）：...
- **决策建议**：[按事前写死的 Go/No-Go 规则，建议继续 / 调参 / 止损]
```

### 5.2 五条工程红线

1. **基底核验**：AppWorld 必须显式加载 `model/Qwen3-4B-theta0-merged`，启动前断言检查路径，严禁静默回退。
2. **全量落盘**：逐轨迹、逐 turn 落盘 `hook_triggered`、`turn_reward`、`advantage`、`token_count`，确保 0 GPU 可二次分析。
3. **路径隔离**：新实验统一放在 `runs/hijack_rl/` 下，不直接复用旧 slurm 脚本硬编码路径。
4. **配对统计**：统一用配对检验（McNemar / 配对置换 / 聚类 bootstrap），绝不只报单次均值差。
5. **诚实止损**：Phase 0 若 $q=1.0$ 未出现 FAIR 上升或 $R_{\text{bare}}$ 退化，立即如实汇报停止，绝不私自篡改环境。

---

## 6. 实验噪声、样本规模与模型-数据匹配的分级管控协议（绿 / 黄 / 红灯机制）

### 🟢 绿灯区：可容忍噪声（记录即可，**继续推进，不要停滞**）

1. **单步 RL 曲线震荡**：单步 `batch reward` / `FAIR` 在 ±5–8pp 内波动属正常采样方差，看 10 步 EMA 和固定验证集。
2. **AppWorld 全局 TGC 小幅波动**：固有噪声底 1.5pp / SD 1.6pp；AppWorld 以高信噪比 **FAIR** 与 **高拦截子组 $R_{\text{bare}}$** 为主诊断信号，高置信度任务级主表放在低噪声的 **MATH-Python (Phase 1)**。
3. **Phase 0/1 单 Seed 探索**：效应量 $\ge 10\text{pp}$ 时允许单 seed 推进，统一在 Phase 3 补 3-seed。
4. **少量基础设施工况失败**：超时/沙箱崩溃 **< 3%** 时按终止状态 mask 掉即可。

### 🟡 黄灯区：可缓解噪声（**Agent 必须当场缓解**，达标再继续）

1. **GRPO 零方差组 > 50%**：执行难度预筛（只保留 Step-0 `1/8 ~ 7/8` 通过的任务）或开启动态重采样。
2. **评测方差偏大（3–8pp 差距 CI 跨 0）**：提高评测采样至 `k=4/8`（`avg@k`）并改用配对检验。
3. **$H_{\text{pre}}$ 与 $H_{\text{post}}$ Step-0 强度差 > 5pp**：微调 $H_{\text{pre}}$ 提示量或 $H_{\text{post}}$ 恢复率 $q$，对齐至 **±3pp 内**。
4. **显存 OOM 或截断终止 > 5%**：开 `gradient_checkpointing` + `bf16` + `micro_batch=1`，调大 `max_tokens`，限制 $K_{\text{retry}} \le 3$。
5. **钩子误拦截率 > 10%**：用 `msh/triggers.py` 收紧判定条件，确保成功侧误触发 $\le 5\%$。

### 🔴 红灯区：致命噪声与失配（**立即熔断停机，必须立刻汇报讨论**）

1. **能力严重失配或未进入劫持区**：Step-0 $R_{\text{bare}} < 5\%$ 或 $> 85\%$，或实测 **$p_{\text{rescue}} \le \bar{R}_G$**（如 AppWorld 4B 旧 auth 钩子）$\Rightarrow$ 立刻停机，禁止在错误象限硬跑。
2. **基底 / 跨模型数据污染**：加载错 base/adapter，或 8B/Mistral warm-start 混用 4B 数据 $\Rightarrow$ 立刻停机修正。
3. **RL 训练崩溃**：平均轮数骤降至 $\approx 1$、输出乱码/复读、KL 激增 > 10×、或 `rollout-train` 一致性 Pearson $r < 0.95$ $\Rightarrow$ 立刻停机排查。
4. **拦截触发率过低（< 5%）**：触发样本过稀疏导致 RGA 与 Vanilla GRPO 无梯度差异 $\Rightarrow$ 立刻汇报更换任务子集或扩展拦截覆盖面。
5. **核心假设在无噪声环境被证伪**：Phase 0（$q=1.0$）跑满 80 步后 FAIR 降到接近 0 且 $R_{\text{bare}}$ 与 `Proactive GRPO` 持平 $\Rightarrow$ 如实汇报决定转向或止损。