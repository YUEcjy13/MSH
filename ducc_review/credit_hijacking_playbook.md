# 论文新方向完整研究与实验执行手册：反应式脚手架在 Agentic RL 中的“功劳劫持”悖论

> **文档性质**：面向科研执行 Agent 的**唯一权威指导手册**（Research Spec & Execution Playbook）。\
> **目标会议**：ICLR / ICML / NeurIPS 主会（Analysis + Principled Method，对标 *Learning Dynamics of LLM Finetuning*, ICLR 2025 与 *TACA*, NeurIPS 2026 的学术品味）。\
> **核心纪律**：
>
> 1. 严格继承 `资产盘点.md` 的统计与排雷纪律（事前写死决策规则、报有效 n 与配对检验、不硬凑无意义指标）；
> 2. **强制汇报机制**：每个阶段结束后必须在指定 **🚩 汇报节点（M1–M4）** 暂停，按 §5 模板汇总结果汇报，经审阅确认后再进入下一阶段；
> 3. **噪声分级管控**：严格执行 §6 的绿/黄/红灯管控协议，杜绝“在严重失配或噪声淹没下硬跑浪费算力”或“因轻微波动过早放弃”。
> 4. **算力红线**：单卡 A6000（48GB）/ L20 优先（避开排队的 `gpuB`），Phase 0–1 的 Go/No-Go 生死验证总预算控制在 **≤ 25 GPU·h**。

---

## 1. 新 Idea 核心内容与顶会级叙事（Storytelling）

### 1.1 标题候选

1. ***When Safety Nets Teach Agents to Fall: Credit Hijacking by Reactive Harnesses in Agentic Reinforcement Learning***（首选，极强画面感与反直觉张力）
2. ***Proactive vs. Reactive Harnesses in Agentic RL: How Runtime Rescue Hooks Hijack Outcome Credit***

### 1.2 一句话核心 Claim

> 在结果奖励强化学习（GRPO / RFT）中，同样能在推理期把成功率从 15% 救到 40% 的两类脚手架——**事前预防型（$H_{\text{pre}}$）与**事后反应式兜底型（$H_{\text{post}}$）——在训练期会产生截然相反的动力学：当 $H_{\text{post}}$ 的拦截兜底成功率 $p_{\text{rescue}}$ 高于组平均奖励 $\bar{R}_G$ 时，GRPO 会给**触发拦截的错误动作**分配严格为正的期望优势（**功劳劫持 / Credit Hijacking**），主动教会模型“先犯错、把脏活外包给脚手架”，导致**带壳分数越刷越高、首次犯错率反升、脱壳裸模型越训越差**；而只需一行代码——**Rescue-Gated Advantage（RGA）**——即可切断犯错步的伪正信用、同时完整保留修复步的正信用，在\*\*一次做对能力（Zero-Shot Competence）**与**报错自救能力（Error Recovery）\*\*上实现双赢。

### 1.3 核心数学机制（3 行定理 + 双相图）

设任务 $x$ 在 GRPO 中采样 $G$ 条轨迹 $\{\tau_1, \dots, \tau_G\}$，二值结果奖励 $R_i \in \{0, 1\}$，组均值 $\bar{R}_G = \frac{1}{G}\sum_{i=1}^G R_i$，组标准差 $\sigma_G$，轨迹级优势 $A_i = \frac{R_i - \bar{R}_G}{\sigma_G + \epsilon}$。

考虑状态 $s_t$ 下策略发出一个**错误动作** $a_t^{\text{err}}$（例如：未登录直接调用私密 API、参数类型错误、语法错误），触发了反应式脚手架 $H_{\text{post}}$（如 `BeforeActionHook` 拦截并返回修复提示 / 自动重试中间件），随后策略从报错中恢复并最终完成任务的条件概率记为：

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
3. 模型产生**脚手架依赖 / 习得性无助（Scaffold Offloading）**：带壳通过率 $R(\pi_\theta, H_{\text{post}})$ 上升，但**首次犯错触发拦截率**随训练步数不降反升，**脱壳裸模型通过率 $R(\pi_\theta, H_0)$ 停滞甚至低于裸训基线**。

#### 双相图（与 NeurIPS 2026 *TACA* 形成完美理论镜像）

将我们的定理与 TACA (`arXiv:2611.11330`) 的负工具信用条件合并，得到多轮重试/兜底 RL 的完整相图：

* **弱兜底区（$p_{\text{rescue}} \ll \bar{R}_G$）**：报错重试大多仍然失败 $\Rightarrow$ 失败轨迹包含更多工具调用词元 $\Rightarrow$ 落入 **TACA 区域**（总工具信用 $C_{\text{tool}} < 0$，模型不敢调工具、训练崩溃）。
* **强兜底区（$p_{\text{rescue}} > \bar{R}_G$）**：生产级 Harness 的拦截/重试钩子非常有效，报错后大概率能救活 $\Rightarrow$ 落入**本文的功劳劫持区域**（错误动作获得伪正信用 $C_{\text{err}} > 0$，模型学会“躺平犯错等壳救”，脱壳能力退化）。

### 1.4 极简因果解法：Rescue-Gated Advantage (RGA)

在 GRPO 计算每一步（turn $t$）的 token 级优势时，利用 Harness 运行时天然产生的布尔日志 `intercepted[i, t] ∈ {True, False}`（表示该 turn 是否触发了 $H_{\text{post}}$ 的拦截/重试钩子），**仅修改 1 行代码**：

$$
A_{i,t}^{\text{RGA-Mask}} = \begin{cases} \min(A_i, 0), & \text{if } \text{intercepted}[i, t] = \text{True} \\ A_i, & \text{otherwise} \end{cases}
$$

* **为什么极其优雅？**
  1. **切断伪正信用**：如果轨迹最终靠兜底成功（$A_i > 0$），触发拦截的犯错步 $t$ 优势被清零（不再奖励犯错）；如果轨迹最终还是失败（$A_i < 0$），犯错步依然承受正常的负惩罚。
  2. **保留自救能力**：紧随其后的成功修复步 $t+1$（`intercepted[i, t+1] == False`）**完整保留 $A_i > 0$**，且历史上下文未被篡改（完全 on-policy）！
  3. **对比消融变体 `RGA-Flip`**：对 `intercepted` 且 $A_i > 0$ 的步施加温和负惩罚 $-\alpha A_i$（$\alpha \in \{0.25, 0.5\}$），检验“清零”与“轻度反转”的稳定性差异（吸取 `CLEANER` 附录 C 用强负 DPO 导致崩溃的教训，以 `RGA-Mask` 为主方案）。

---

## 2. 相关工作深度分析与精准防撞车矩阵

基于附件提供的 6 篇 2026 年最新顶会/预印本论文，确立本文绝不撞车的精确生态位：

| 相关工作 | 核心做法与发现 | 与本文的本质区别（审稿人防守话术） |
| :--- | :--- | :--- |
| **CLEANER** (`2601.15141`, ICLR'26 SPOT Workshop) | 指出结果奖励 RL 中出错代码 $c_{\text{err}}$ 和修复代码 $c_{\text{corr}}$ 共享正优势（Trajectory Noise）。提出 **SAAR**：出错时回滚并**删掉错步**，把修复步硬拼到原始历史里（再用 30% 原轨迹混合保自救）。附录 C 尝试用 online-DPO 惩罚错步但崩溃。 | **1. 研究对象不同**：CLEANER 只看被动环境报错；本文研究**主动脚手架设计（等强度 $H_{\text{pre}}$ vs $H_{\text{post}}$）**，揭示“越强的兜底壳把裸模型训得越差”的相变。<br>**2. 方法优势（核心反杀点）**：SAAR 删掉错步会破坏 on-policy 条件分布（需 RadixAttention 重算 logits）并**阉割报错自救能力**；本文的 **RGA** 零额外 rollout 开销、不篡改上下文，在 **Zero-Shot 一次做对率 × Error-Recovery 报错自救率** 的二维前沿上全面支配 SAAR。 |
| **TACA** (`2611.11330`, NeurIPS 2026) | 发现 MT-GRPO 中失败轨迹重试多导致工具词元占比高，产生\*\*负工具信用（$C_{\text{tool}} < 0$）\*\*导致工具能力崩溃；提出 Advantage Projection + Decision Contrast + Supervised Replay。 | **完美镜像互补**：TACA 刻画的是“重试救不活（$p_{\text{rescue}} < \bar{R}_G$）”导致的**负信用抑制**；本文刻画的是强反应式 Harness 下“重试救得活（$p_{\text{rescue}} > \bar{R}_G$）”导致的**伪正信用劫持**。两者共同构成完整的重试动力学双相图。 |
| **PATS** (`2607.21419`, AAAI 2027) | 指出推理期有效的文本技能在训练期可能损害学习，提出动态增删的**文本提示脚手架**（EXPAND/REVISE/COMPRESS）。 | **脚手架类型与机制完全正交**：PATS 研究**事前文本提示（$H_{\text{pre}}$）导致的组内方差 $\sigma_r$ 坍缩；本文研究**事后运行时拦截/重试钩子（$H_{\text{post}}$）**导致的步级信用**符号反转。 |
| **MHRL** (`2609.04518`, 2026.09) | 对比多 Harness GRPO 的 Within vs. Cross 组归一化，发现 RL 增益远小于跨 Harness 差异且难迁移到未见 Harness。 | **层析互补**：MHRL 研究**跨 Harness 的组归一化边界**；本文深入**单条轨迹内部**，解释了为什么在强反应式 Harness 里训练后脱壳/换壳性能会崩塌。 |
| **LEGO-RL** (`2608.17393`) & **OpenForge-RL** (`2607.21557`) | 2026 年两大 Harness-Native RL 基础设施，把 Claude Code / OpenHands / OpenClaw 直接接入 veRL/GSPO 端到端训练。**两篇都在分析节明确指出：RL 显著提升了自检，但 Error Recovery 依然最弱/几乎不动！** | **直接靶子与痛点背书**：它们把生产 Harness 当作中性黑盒环境；本文揭示了黑盒 Harness 内部的反应式拦截/重试逻辑正是导致信用扭曲和脱壳依赖的隐形陷阱，且 RGA 可零改造无缝接入其 proxy 日志。 |
| **Harness Scaling** (`2610.29458`, 2026.10) | 将 Harness 分解为 $S \times T \times O \times C \times W$ 五维，用正交设计做跨 Harness 泛化。 | **正交维度**：Harness Scaling 靠增加壳的多样性换泛化；本文解决单壳/多壳中\*\*反应式控制流（Workflow/Observation 报错钩子）\*\*本身的信用分配缺陷，两者可叠加。 |

---

## 3. 现有项目资产复用映射与硬件适配

基于 `资产盘点.md`，以下资产可直接零成本复用，**严禁重复造轮子**：

1. **核心模型（均已本地下载）**：
   * 主实验模型：`model/Qwen3-4B-theta0-merged`（AppWorld 专用，**严禁误用 raw base**）以及 `Qwen3-4B-Instruct-2507`（合成环境 / 第二环境通用）。
   * 规模与跨族验证：`Qwen3-8B`、`Mistral-7B-Instruct-v0.3`。
2. **现成代码模块**：
   * `msh/harness.py`：**已经完整实现了 `BeforeActionRule` 和 `BeforeActionHook`！**（声明式前置条件，命中即不执行动作并返回合成观测，且记录被拦步骤——这就是现成的 $H_{\text{post}}$ 装置，只需在 trajectory 记录里透传一个布尔字段 `hook_triggered: bool` 即可接入 RGA）。
   * `msh/agent.py`：已支持 `prompt_text=`（用于实现 $H_{\text{pre}}$）与 `before_action_hook=`（用于实现 $H_{\text{post}}$）。
   * `msh/synthetic.py`：已有可控合成工具调用环境骨架，可 2 小时内改造成 Phase 0 的确定性多步工具环境。
   * `msh/backends.py` / `msh/worker.py` / `msh/stats.py`：复用 vLLM 推理、AppWorld 并行 rollout 与聚类 bootstrap / 配对检验统计工具。
3. **硬件与训练栈适配（A6000 48GB / L20）**：
   * **严禁使用 `gpuB`**（排队至 2027-01-02）。全部脚本按 **1–2× A6000 (48GB)** 设计。
   * **RL 训练实现**：对 `Qwen3-4B` 采用 **LoRA GRPO**（`r=16, alpha=32`，全线性层或 `q,k,v,o,gate,up,down`，开启 `gradient_checkpointing=True` + `bf16`）。
   * **单卡/双卡显存控制**：`group_size G = 8`，`prompts_per_step = 8`（每步 64 条轨迹），`micro_batch_size = 1` + 梯度累积，`lr = 2e-6`（参考 `CLEANER` 表 5 对 Qwen3-4B 的成熟配置），`kl_coef = 0.01`，clip `(0.20, 0.28)`。单张 A6000 48GB 即可稳定跑通，双卡（1 卡 vLLM rollout + 1 卡 PyTorch LoRA 更新）速度翻倍。
4. **绕开 AppWorld 噪声底（1.5pp / SD 1.6pp）的核心指标设计**：
   * 不再把高噪声的全局 AppWorld TGC 当唯一指标！本论文的**四大核心指标**中，前三个具有极高信噪比：
     1. **First-Attempt Interception Rate (FAIR $\downarrow$)**：每条轨迹首次尝试就触发 $H_{\text{post}}$ 拦截的比例（**极低噪声，直接度量模型是否患上“习得性无助”**）；
     2. **Bare-Model Pass Rate ($R_{\text{bare}} \uparrow$)**：训练完成后**彻底拆掉 $H_{\text{post}}$** 的裸模型任务通过率（度量真实内化程度）；
     3. **Scaffolded Pass Rate ($R_{\text{scaff}} \uparrow$)**：保留 $H_{\text{post}}$ 时的带壳通过率；
     4. **Error-Recovery Rate (ERR $\uparrow$)**：在测试时人为注入一次报错/拦截，模型在下一轮成功自救的比例（**专门用于一刀切开 RGA 与 CLEANER-SAAR 的差距**）。

---

## 4. 完整分阶段实验执行计划（含强制汇报节点）

### Phase 0（Day 1–2，约 6–8 GPU·h）：可控合成多步工具环境 Go/No-Go 生死验证

**目的**：在 100% 确定性、零环境噪声、秒级 rollout 的合成环境里，**无混淆地验证定理 1 的相变曲线与 RGA 的因果反转**。如果这一步跑不出来，立刻止损，不浪费后续算力。

* **数据集与环境构造**（基于 `msh/synthetic.py` 扩展，约 200 行 Python）：
  * **任务形态**：2 步/3 步确定性 API 工具调用任务（例如：调受保护数据接口前必须先调 `auth_token(service)`；或调 `query_db` 时必须按隐式规则传特定格式参数）。共生成 200 条训练任务、100 条留出测试任务（实体与参数完全 disjoint）。
  * **模型**：`Qwen3-4B-Instruct-2507`（LoRA `r=16, alpha=32`）。
  * **关键可控旋钮——兜底强度 $p_{\text{rescue}}$**：
    * 构造 **裸环境 $H_0$**（无提示、无拦截，犯错直接返回模糊报错或失败）；
    * 构造 **事前预防壳 $H_{\text{pre}}$**（在 system prompt 显式给出前置规则）；
    * 构造 **事后反应式兜底壳 $H_{\text{post}}(q)$**：当模型犯错时拦截并返回精确修复指引，以可控概率 $q \in \{0.2, 0.5, 0.85, 1.0\}$ 允许成功恢复（精确扫描相变点 $p_{\text{rescue}} = \bar{R}_G$！）。
* **实验组（每组 80 步 GRPO，单卡 A6000 约 1–1.5 小时/组）**：
  1. `Bare GRPO`（在 $H_0$ 中训练）
  2. `Proactive GRPO`（在 $H_{\text{pre}}$ 中训练，推理期通过率与 $H_{\text{post}}(0.85)$ 对齐）
  3. `Reactive GRPO` × 3 档兜底强度：$q \in \{0.2, 0.85, 1.0\}$（验证 TACA 弱兜底区 vs 本文强兜底区的双相图）
  4. `Reactive GRPO + RGA-Mask`（在 $H_{\text{post}}(1.0)$ 中训练，1 行代码掩码）
  5. `Reactive GRPO + CLEANER-SAAR`（在 $H_{\text{post}}(1.0)$ 中训练，按 `cleaner.pdf` §4 删掉犯错步重拼）
* **事前写死的 Go/No-Go 通过线**：
  * **Go 条件 1（现象成立）**：在 $H_{\text{post}}(1.0)$ 下，`Reactive GRPO` 的 **FAIR（首次犯错触发拦截率）随训练步数上升或居高不下**，且**脱壳裸分 $R_{\text{bare}}$ 显著低于 `Proactive GRPO` 甚至低于 `Bare GRPO`**（差距 $\ge 10\text{pp}$）；
  * **Go 条件 2（RGA 反转）**：`RGA-Mask` 将 FAIR 压低至接近 0，且 $R_{\text{bare}}$ 反超 `Reactive GRPO` $\ge 15\text{pp}$，同时在人为注入报错测试中 **ERR（自救率）显著高于 `CLEANER-SAAR`**。

> ### 🚩 汇报节点 M1（Phase 0 结束，预计消耗 6–8 GPU·h）
>
> **Agent 必须在此暂停并汇报**：
>
> 1. 给出 5 组实验的训练动态曲线数据（Step 0 / 20 / 40 / 60 / 80 的 $R_{\text{scaff}}$、$R_{\text{bare}}$、FAIR、ERR）；
> 2. 画出 $q \in \{0.2, 0.85, 1.0\}$ 下的双相图验证结果（实测 $p_{\text{rescue}} - \bar{R}_G$ 与犯错步期望优势的符号是否吻合定理 1）；
> 3. 按 §6 填写绿/黄/红灯噪声审计结果，等待我审阅确认 Go/No-Go 后再启动 Phase 1。

---

### Phase 1（Day 3–5，约 15–20 GPU·h）：AppWorld 真实代理环境验证

**目的**：在真实多步代码代理基准 **AppWorld** 上复现“功劳劫持”与 RGA 反转，直接复用已有的 `BeforeActionHook` 和 `Qwen3-4B-theta0-merged`。

* **数据集与任务划分**：
  * 训练集：AppWorld 官方 `train`（90 题）+ 过滤去重后的扩展池中涉及认证/受保护 API 及高频参数校验的任务（精选 \~120 题作为高信号 RL 池，参考 `LEGO-RL` §4.3 过滤掉 0/8 和 8/8 零方差任务以提升 GRPO 有效梯度密度）。
  * 测试集：AppWorld 官方 `dev`（57 题，**严格 disjoint**，评测时报告全集 + 认证/高拦截子组）。
* **模型**：`model/Qwen3-4B-theta0-merged`（LoRA GRPO，`lr=2e-6`, `G=8`, `prompts_per_step=8`, 60–100 步）。
* **两种等强度 Harness 构造（复用 `msh/harness.py`）**：
  * **$H_{\text{pre}}$（事前预防壳）**：在 `prompt_text` 中注入精简的前置规则（如“调用 phone/venmo/spotify 等受保护 App 前必须先查 `api_docs` 并调用 `login` 获取 `access_token`”）。
  * **$H_{\text{post}}$（事后反应式兜底壳）**：复用已有的 `BeforeActionHook`（拦截未登录调用、缺必填参数调用、或语法报错），返回精确的合成观测提示，并记录 `hook_triggered=True`。
  * *对齐检查（0.5 GPU·h）*：训练前先在 `dev` 上测 Step-0 的 $\theta_0$ 在 $H_0$、$H_{\text{pre}}$、$H_{\text{post}}$ 下的通过率，确认 $H_{\text{post}}$ 确实能显著拉高通过率（满足 $p_{\text{rescue}} > \bar{R}_G$）。
* **对比臂（4 组，每组 2× A6000 约 4–5 GPU·h）**：
  1. `Bare GRPO`（$H_0$ 训练）
  2. `Reactive GRPO`（$H_{\text{post}}$ 训练，原生 GRPO）
  3. `Reactive GRPO + RGA-Mask`（$H_{\text{post}}$ 训练 + 1 行优势掩码）
  4. `Reactive GRPO + CLEANER-SAAR`（$H_{\text{post}}$ 训练 + 删掉被拦截步重拼）
* **评测矩阵（每个最终 checkpoint 跑 3 种测试，k=4 取均值与聚类 bootstrap CI）**：
  * `Eval-Bare`（$H_0$ 下测 $R_{\text{bare}}$ 与首次犯错率 FAIR）；
  * `Eval-Scaff`（$H_{\text{post}}$ 下测 $R_{\text{scaff}}$ 与 FAIR）；
  * `Eval-Recovery`（在测试集上对原本做对的步人为注入一次模拟报错，测下一轮自救率 ERR）。

> ### 🚩 汇报节点 M2（Phase 1 结束，预计累计 22–28 GPU·h）
>
> **Agent 必须在此暂停并汇报**：
>
> 1. Step-0 对齐表（$H_0$ vs $H_{\text{pre}}$ vs $H_{\text{post}}$ 的初始通过率与实测 $p_{\text{rescue}}$）；
> 2. 4 组臂的训练曲线（重点看 FAIR 拦截率是否出现“原生 GRPO 上升/持平 vs RGA 骤降”的剪刀差）；
> 3. AppWorld `dev` 评测表（$R_{\text{bare}}$、$R_{\text{scaff}}$、FAIR、ERR 及聚类 bootstrap 95% CI）与 §6 噪声审计结果；
> 4. 等待我审阅确认真实环境信号强度后，再决定 Phase 2 第二环境的最终选型。

---

### Phase 2（Day 6–8，约 20–25 GPU·h）：第二环境泛化 + 算法全家桶对比（直接对标 CLEANER & TACA）

**目的**：彻底补齐“单环境”短板，并在低噪声、高共识的公开基准上与 **CLEANER (`2601.15141`)** 和 **TACA (`2611.11330`)** 进行公平的头对头对比。

* **第二环境选型（二选一，强烈推荐选项 A）**：
  * **选项 A（首选，零安装风险、直接对标 CLEANER & TACA）：MATH + Python 解释器 + 反应式 Linter/Traceback 兜底钩子**
    * **数据集**：训练集用 `MATH`（Level 3–5 子集，2,000 题，直接复用 TACA §5.1 的数据设置）；测试集用 `MATH500` + `AMC23`（确定性极强、零环境噪声！）。
    * **反应式 Harness ($H_{\text{post}}$)**：在 Python 执行器前加一个确定性静态/运行时拦截钩子（拦截未导入库如 `sympy/math`、语法错误、未 print 输出、超时死循环，返回精确修复提示并允许重试）。
  * **选项 B（备选，若安装顺利）：BFCL v3 Multi-Turn**
    * 在函数调用多轮环境中加入确定性 Schema/参数校验拦截钩子（对标 `HinT-SD` EMNLP'26）。
* **模型与对比臂**：
  * 主模型：`Qwen3-4B-Instruct-2507`（LoRA GRPO，100–150 步）。
  * 完整 6 臂对照：`Bare GRPO`、`Proactive GRPO`、`Reactive GRPO`、`Reactive + TACA (Advantage Projection)`、`Reactive + CLEANER (SAAR)`、`Reactive + RGA-Mask`（+ 消融 `RGA-Flip`）。
* **核心产出图**：
  * **帕累托前沿图（Zero-Shot Competence vs. Error Recovery）**：展示 `Reactive GRPO` 掉在左下/右下角（依赖壳），`CLEANER-SAAR` 抬高了 Zero-Shot 但压垮了 Error Recovery，唯有 `RGA-Mask` 位于右上角帕累托最优！

> ### 🚩 汇报节点 M3（Phase 2 结束，预计累计 45–53 GPU·h）
>
> **Agent 必须在此暂停并汇报**：
>
> 1. 第二环境 6 臂完整主表（$R_{\text{bare}}$、$R_{\text{scaff}}$、FAIR、ERR 及统计检验）；
> 2. `RGA-Mask` vs `RGA-Flip` 消融结果与 §6 噪声审计结果；
> 3. 确认是否需要进入 Phase 3 做跨模型/跨规模收尾。

---

### Phase 3（Day 9–12，约 15–25 GPU·h）：跨模型规模/家族验证 + 统计严谨性收尾

**目的**：满足顶会（ICLR/ICML/NeurIPS）对广度与统计显著性的硬要求。

1. **跨规模与跨族验证**（在 Phase 0 合成环境 + Phase 2 第二环境上跑，省算力）：
   * **跨规模**：`Qwen3-8B`（LoRA GRPO，2× A6000 48GB），验证功劳劫持并非 4B 小模型假象；
   * **跨家族**：`Mistral-7B-Instruct-v0.3`（LoRA GRPO），验证跨架构普适性。
2. **多 Seed 复现**：
   * 在核心对比（`Reactive GRPO` vs `RGA-Mask` vs `CLEANER-SAAR`）上补齐 **3 个随机种子**，报告 `mean ± SD` 与配对检验 $p$ 值。
3. **机制深挖（0 GPU 二次分析）**：
   * 从已保存的 rollout 日志中，按步统计 `C_err`（被拦截犯错步的累计正优势占比）与 `C_rec`（成功修复步的累计正优势占比），直接画出定理 1 预测的梯度符号演化图（对标 TACA Figure 3/4）。

> ### 🚩 汇报节点 M4（Phase 3 结束，论文定稿前最终审计）
>
> **Agent 必须在此暂停并汇报**：
>
> 1. 跨模型（4B / 8B / Mistral-7B）× 跨环境（Synthetic / AppWorld / MATH-Python）全套主表；
> 2. 3-seed 统计检验与所有最终论文图表（Figure 1–5）；
> 3. 启动论文正文撰写。

---

## 5. 给执行 Agent 的汇报模板与防踩坑红线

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

### 5.2 五条不可逾越的工程红线（吸取 `资产盘点.md` 的血泪教训）

1. **基底核验红线**：AppWorld 实验必须显式加载 `model/Qwen3-4B-theta0-merged`，并在脚本启动前断言检查 adapter/base 路径，**严禁静默回退到 raw base 或其他模型**。
2. **数据落盘红线**：所有 rollout 必须**逐条轨迹、逐 turn 落盘**（含 `hook_triggered`、`turn_reward`、`advantage`、`token_count`），确保后续可做 0 GPU 深度二次分析。
3. **环境变量红线**：不直接复用旧 slurm 脚本里的硬编码路径，新实验统一放在独立目录 `runs/hijack_rl/` 下管理。
4. **统计口径红线**：所有对比均使用**配对检验**（McNemar / 配对置换 / 聚类 bootstrap），绝不只报单次运行的均值差。
5. **诚实记录红线**：若 Phase 0 中 `Reactive GRPO` 在 $q=1.0$ 下未出现 FAIR 上升或 $R_{\text{bare}}$ 退化，**如实汇报并立即停止**，绝不篡改环境或硬凑结论。

---

## 6. 实验噪声、样本规模与模型-数据匹配的分级管控协议（绿 / 黄 / 红灯机制）

> **设计初衷**：结合本项目此前在 AppWorld 上踩过的深坑（1.5pp 噪声底、8B 用 4B 数据 warm-start、有效 n 过小、零方差组淹没梯度），明确划定**三类问题的处置边界**，避免 Agent 在“遇到轻微波动就瞎停”或“遇到致命失配还硬烧算力”两个极端之间摇摆。

### 🟢 绿灯区：可容忍噪声（记录即可，**继续推进实验，不要停滞**）

| 噪声 / 局限类型 | 判定阈值与表现 | 为什么可容忍 & 正确处置方式 |
| :--- | :--- | :--- |
| **1. 单步 RL 训练曲线震荡** | GRPO 单步 `batch reward` 或 `FAIR` 在 ±5–8pp 内上下波动 | 每步仅 8 prompts × 8 rollouts，天然存在采样方差。**处置**：看 10 步移动平均（EMA）和固定验证集曲线，不因单步毛刺调参。 |
| **2. AppWorld 全局 TGC 小幅波动** | 同一模型两次重跑相差 ≤ 2pp，或 57 题 `dev` 上某非核心子组 CI 轻微跨 0 | AppWorld 固有噪声底为 1.5pp / SD 1.6pp。**处置**：在 AppWorld 上以高信噪比的 **FAIR（首次拦截率）** 与 **认证/高拦截子组 $R_{\text{bare}}$** 为主诊断信号，全局 TGC 仅作辅证；高置信度任务级主表放在低噪声的 **MATH-Python (Phase 2)** 上拿。 |
| **3. Phase 0/1 的单 Seed 探索差异** | Phase 0/1 阶段仅跑 1 个 seed，效应量极大（如 $\ge 10\text{pp}$） | 探索期优先验证方向与相变机制，不必过早消耗 3× 算力。**处置**：Phase 0–1 允许单 seed 推进，统一在 Phase 3 补齐 3-seed 统计检验。 |
| **4. 少量基础设施工况失败** | 单批 rollout 中超时/沙箱崩溃占比 **< 3%** | 参考 `LEGO-RL` §4.3，少量环境异常属正常现象。**处置**：按终止状态 mask 掉异常轨迹（不计入梯度与分母），日志记录比例即可。 |

### 🟡 黄灯区：可缓解噪声（**Agent 必须当场执行缓解措施**，缓解后达标再继续）

| 噪声 / 失配类型 | 触发条件 | 强制缓解方法（执行后写入汇报） |
| :--- | :--- | :--- |
| **1. GRPO 零方差组过多（有效梯度稀释）** | 单批中全对（8/8）或全错（0/8）的任务组占比 **> 50%** | **方法**：执行难度预筛（Difficulty Screening，参考 `LEGO-RL` §4.3）——只保留 Step-0 下 `1/8 ~ 7/8` 通过的任务进入 RL 池，或开启 DAPO 风格的动态重采样（Dynamic Sampling）丢弃零方差组。 |
| **2. 评测样本量不足 / 方差偏大** | 核心对比差距在 3–8pp 之间，单次 `k=1` 评测 95% CI 跨 0 | **方法**：① 评测时提高每题采样次数至 **`k=4` 或 `k=8`**（`avg@k`）；② 改用**配对检验**（同一题同一 seed 组内配对 McNemar / 聚类 bootstrap），严禁只看边缘 CI 浪费功效。 |
| **3. $H_{\text{pre}}$ 与 $H_{\text{post}}$ 推理期强度未对齐** | Step-0 时 $R(\theta_0, H_{\text{pre}})$ 与 $R(\theta_0, H_{\text{post}})$ 相差 **> 5pp** | **方法**：在正式训 RL 前，微调 $H_{\text{pre}}$ 的提示信息量或 $H_{\text{post}}$ 的恢复概率 $q$，使两者在 Step-0 推理通过率对齐在 **±3pp 以内**，确保“同推理收益、异训练动力学”的对照无懈可击。 |
| **4. 长上下文 OOM 或回复截断** | 出现显存 OOM 或因 `max_tokens` 截断导致轨迹异常终止 **> 5%** | **方法**：① 强制开启 `gradient_checkpointing` + `bf16` + `micro_batch_size=1`；② 检查并调大 `max_tokens`（AppWorld 至少 1024/turn，MATH-Python 至少 2048/turn），同时限制单条轨迹最大重试次数 $K_{\text{retry}} \le 3$。 |
| **5. 反应式钩子误拦截（特异性不足）** | $H_{\text{post}}$ 在“原本能直接做对”的动作上误触发率 **> 10%** | **方法**：复用 `msh/triggers.py` 做特异性审计，收紧 `BeforeActionHook` 的正则/AST 判定条件，确保只拦截真错误（成功侧误触发率 $\le 5\%$）。 |

### 🔴 红灯区：致命噪声与模型-数据失配（**立即熔断停机，禁止继续烧算力，必须立刻汇报讨论**）

| 致命问题 | 触发条件（任一命中即熔断） | 为什么必须立刻停机汇报 |
| :--- | :--- | :--- |
| **1. 模型-数据集能力严重失配（地板/天花板效应）** | Step-0 裸模型通过率 $R_{\text{bare}} < 5\%$（全错无信号）或 $> 85\%$（已饱和无提升空间）；**或者** $H_{\text{post}}$ 没能满足相变前提（实测 $p_{\text{rescue}} \le \bar{R}_G$） | 若 $p_{\text{rescue}} \le \bar{R}_G$，模型根本不在定理 1 预测的“功劳劫持区”，硬跑 100 步只能复现 TACA 或空结果。**必须汇报并调整任务难度或增强 $H_{\text{post}}$ 兜底提示。** |
| **2. 基底 / 跨模型数据污染** | 发现加载了错误的 base/adapter（如 AppWorld 误用 raw base），或跨模型实验（8B/Mistral）的 warm-start 数据混用了 4B 生成轨迹 | 直接导致对比失效（重演 E50/E69 惨剧）。**必须立刻停机修正基底并重跑。** |
| **3. RL 训练崩溃 / 策略退化** | 训练中出现：平均轮数骤降至 $\approx 1$（放弃调工具）、输出乱码/复读、KL 散度激增 > 10×、或 `rollout-train` 概率一致性 Pearson $r < 0.95$ | 参考 `LEGO-RL` 附录 C，属于优化器/学习率/格式解析器崩溃，继续训毫无意义。**必须立刻汇报排查学习率、clip 范围或 `RGA-Flip` 惩罚系数。** |
| **4. 拦截触发率过低（样本稀疏）** | 在 `Reactive GRPO` 训练中，每批轨迹触发 $H_{\text{post}}$ 拦截的比例 **< 5%** | 触发样本太少，RGA 与原生 GRPO 几乎无梯度差异，测不出效应。**必须汇报并更换更能暴露该类错误的任务子集或扩展拦截规则覆盖面。** |
| **5. 核心假设在无噪声环境下被证伪** | Phase 0（合成环境，$q=1.0$）跑满 80 步后，`Reactive GRPO` 的 FAIR 反而降到接近 0 且 $R_{\text{bare}}$ 与 `Proactive GRPO` 持平 | 说明功劳劫持机制在当前设置下不成立。**严禁私自篡改环境凑结果，必须立刻如实汇报决定转向或止损。** |