# g8 精读笔记：内化/外化分流与模型–harness 协同进化（对照 v0.3）

> 对照文档：`MSH_CoEvolution_Research_Proposal_v0.3.md` §0、§3、§5、§6。"与 v0.3 的关系"按三个贡献分别写：C1 = MSH 最小充分帮助；C2 = 按可学性 κ 与可部署性做内化/外化分流；C3 = 模型、部署 harness、教学 harness 共享帮助画像的三方系统（学会即剪枝、重试被拒组件、转移搜索预算）。
> 文本来源：`/home/work/rsi/paper/_txt/`。数字均注明原文表/节号；没读到的写"未在文中找到"。

---

## 2608.01234 Learning What to Remember and What to Internalize in LLM Self-Evolution via Adaptive Memory-Parameter Coordination（COVE）

- 基本信息：arXiv v1 2026-08-02 / 中科大、港城大、合肥师范、西交 / 代码 `https://anonymous.4open.science/r/cove-8BCC/`（§4.4 末）
- 问题与动机：harness 侧记忆（Evo-Memory 式）在模型能力不足时几乎无用（MiniF2F 上检索条目从 2 增到 8，成功率提升 <3%，§1、图 2）；参数侧直接内化又会记住易变的表层形式（WikiTableQuestions 改 API 名后，成功率 40.5%→16.5%，API 正确率 96.5%→54.0%，表 1）。所以要决定每份经验走哪个通道、何时切换、知识最后存在哪。
- 方法：
  1. **任务级路由器（§4.2）**。输入：任务描述 τ_i 和执行反馈 f_i（结果状态、标量分数、评测器给的诊断消息）。由一个"受约束的 judge"（LLM）直接输出决策记录 d_i=(m_i, s_i, r_i)：m_i ∈ {harness_only, parametric_candidate, hybrid}，s_i 是自由文本描述符（如 `dynamic_tool`、`logical_rigor`），r_i 是一句理由。论文明确说**不是**由固定维度信号向量打分得出。判定标准是文字描述：失败来自易变或上下文内知识 → harness_only；任务奖励"难以写成 prompt 的可内化能力" → parametric_candidate；两类信号都明显 → hybrid。路由粒度是**单个任务实例**。
  2. **阶段感知调度（§4.3）**：对 parametric_candidate / hybrid 的任务族，触发参数更新的条件是 Trigger = Plateau ∨ DataSufficient ∨ ColdStartFailure。Plateau 指最近 w 个 episode 成功率或平均奖励的提升小于 ε；DataSufficient 指高质量轨迹数 |D_q| ≥ N；ColdStartFailure 指该族前 k 个任务的成功率低于 τ_c（先训练建立能力底线，Lean 属于这种情况）。w、ε、N、k、τ_c 的取值未在文中找到。
  3. **知识类型标注（§4.4.1）**：每条候选记忆由另一个受约束 judge 标为 volatile / stable / strategic。被反复修订的非易变条目自动升级为 volatile。volatile 条目在 rollout 中用 `<volatile>…</volatile>` 包裹。注意：路由（第 1 条）和知识类型标注是**两个不同的 judge 决策**。
  4. **反背诵奖励**：训练前把易变条目里的名字随机改名，奖励 R = R_task − λ·I[使用了过时或未出现的易变名字]。stable 条目不受惩罚。
  5. **记忆释放（§4.4.2，"内化后停用"的具体条件）**：训练后对每条 stable 记忆 k_j 在留出子集 D_held 上做 A/B：A 检索上下文含 k_j，B 去掉 k_j，Δ_j = Score_A(k_j) − Score_B(∅)。**若训练后 Δ_j 低于阈值，且 k_j 在训练前有正效用**，标记为已内化，退出在线检索（可留档审计）。volatile 条目永不释放。算法 1 第 19–27 行还有第三支：没有被证明有效用的条目直接丢弃。阈值取值、是否做显著性检验未在文中找到。
  6. 目标函数：max Σ R_i − α Σ C_i^tok − β Σ C_m^train（§4.1）。
- 实验设置：Qwen3-8B，4×A100 80GB，上下文 16,384、生成 8,192（§5.1）。任务：WikiTableQuestions、HotpotQA、APPS、MiniF2F（Lean4）、MATH。基线：原始 Qwen3-8B、Evo-Memory（harness 侧）、Self-Challenging（参数侧，作者按论文协议复现）、消融 Harness-only 与 Parametric-only。参数侧训练按附录 A 的 token 记账以 GRPO 完成长度为锚，Self-Challenging 的单步 REINFORCE 等价于拒绝采样 SFT。
- 关键结果：
  - 表 2：Ours 成功率 Lean4 7.0 / APPS 33.4 / TableQA 50.0 / HotpotQA 69.6 / MATH 91.7 / Hybrid 子集 24.1；Parametric-only 分别为 6.2 / 33.1 / 47.0 / 69.4 / 91.6 / 21.3；Harness-only 在 TableQA 上 53.5，高于 Ours。平均训练 token 2.0K vs 14.1K（−86%）。
  - 表 3（路由消融，APPS/MATH/TableQA/HotpotQA）：Always-Both 69.0 分、14.1K token/实例；Random-Route 62.7、7.1K；Ours 65.0、2.3K（0.16×）。**路由器省了 84% 的训练开销，但平均分比 Always-Both 低 4.0 分。**
  - 脚注 1：用 Qwen3-8B、GPT-4o-mini、DeepSeek-v3.2 做路由器，结果一致率 >95%。
  - 表 1：做了易变性标注和反背诵奖励后，改名测试集成功率 32.4%，API 正确率 92.5%。
  - §5.3：路由器把较多 MATH 任务分给 harness，理由是"模型推理时已经做得好"。这说明路由实际参考了当前表现，但只是 judge 读反馈后的判断，不是测量。
- 局限：作者没有单独写局限节。我看到的问题：
  - **可学性没有任何实测**。"parametric_candidate"由 LLM judge 读文字反馈判断；ColdStartFailure、Plateau 是学习曲线信号，决定的是"何时训练"，不是"学不学得会"。
  - 记忆释放的 A/B 只在 stable 条目上做，没有置信区间和阈值取值。
  - 路由按实例而不是按失败簇，没有可部署性概念（记忆总能注入上下文）。
  - 平均分低于 Always-Both，说明省算力有代价。
  - 记忆是检索文本，不是可执行组件。
- 与 v0.3 的关系：
  - **C1（MSH）**：重合度低。COVE 的 memory-aware rollout 把检索到的记忆注入训练轨迹，并且训练数据**保留**这些记忆（§4.4.1 "temporary scaffold that raises the density of useful training signal"）。这对应 v0.3 表 1 中"训练数据含帮助 = 保留"那一类，可作为 C1 拼接构造的反例。COVE 不定位决定性步，也不选帮助量。
  - **C2（分流）**：重合度**高**，是本组最接近的工作。问题表述一样（记什么、内化什么），输出也一样（harness 通道 / 参数通道 / 两者）。v0.3 剩下的差异有四点：(a) 决策依据是对数概率上实测的 κ̄_c，COVE 用 LLM judge 读文字反馈；(b) 决策单位是失败簇，COVE 是任务实例；(c) v0.3 有可部署性检验 D1–D4，COVE 没有，它的易变/稳定区分回答的是"该不该留在外部"，不是"部署时能不能合法提供"；(d) v0.3 外化的是可执行组件（规则、hook、观测格式化），COVE 外化的是检索记忆。
  - **C3（三方系统）**：重合度**中到高**，主要在"学会即剪枝"上。COVE 的记忆释放就是"训练后做消融，增益消失就停用"，与 v0.3 §6.4 机制一的 Δ^prune 消融同构。差异：COVE 对**所有** stable 条目在每次训练后统一做 A/B，没有像 v0.3 那样由 κ̄_c 下降触发、并按来源簇定位组件；没有置信区间规则；没有"重试被拒组件"和"转移搜索预算"；没有独立的教学 harness。
  - 可借用：Trigger = Plateau ∨ DataSufficient ∨ ColdStartFailure，可作为 v0.3"暂缓"簇何时重评的规则；"训练前有正效用 ∧ 训练后效用低于阈值"的双条件剪枝，比 v0.3 只看训练后消融更严格，能排除本来就没用的组件；反背诵改名测试可用于检验内化后是否记住了表层 API 名。
  - 作为 baseline：必须做，v0.3 §7.3 已经列入。实现方法：用一个 LLM 读（任务、反馈、诊断）输出 {internalize, externalize, both}，替换 §5.2 的 κ̄_c 规则，其余流程不变；剪枝改用 COVE 的双条件 A/B。代码有匿名链接，可先查是否可用。
- 原文关键句：
  - "the judge emits the channel directly and attaches the signals as an interpretable trace"（§4.2）
  - "If the performance drop Δ_j … is below a threshold after training, and if k_j previously had positive utility before training, the entry is marked as internalized and released from online retrieval."（§4.4.2）

---

## 2607.28802 Model or Harness? An Interaction-Centric Taxonomy for Localizing Agent Failures（Model or Harness?）

- 基本信息：arXiv v1 2026-07-30 / Scale AI / 代码：未在文中找到（judge 基于 Claude Agent SDK 搭建，附录 A.1）
- 问题与动机：同一个可见失败可能需要模型后训练、harness 工程、环境重设计或 benchmark 修复，但结果级标签分不出来（"repair-assignment problem"）。已有分类大多绑定某个 benchmark，也不标注由谁负责。
- 方法：
  1. 把 agent 系统拆成组件（Model、Owner、Grader、Third party、Context、Memory、Tool、Local env、External env，表 1）。每个失败记为 `COMP1 — COMP2 · fault: SIDE`，即一条交互边加一个过错方。
  2. **fault side 的判定规则**：正文写的是"如果一个更强的模型在相同条件下能避免或从中恢复，就记为模型侧"（§1 贡献、§7）。但给 judge 的 Turn 2 指令写的是"assign fault to the component whose own behavior failed, not to whoever could have prevented it"（附录 A.1）。两处表述不一致，论文没有讨论。
  3. 多个错误时，从系统级失败往回追，标"执行此后无法恢复的最早失败"（沿用 Barke et al. 2026 的 critical failure 定义）。
  4. 共 41 种失败模式，其中 36 种归模型、5 种归周边组件（图 2）。
  5. 用 agent-as-a-judge 验证可复现性：三轮流程（证据重建 → 分类 → 按消歧规则反思，图 4 列出 10 条消歧规则）。
- 实验设置：40 个 worked examples（来自公开 benchmark、system card、报告、轨迹）。四个 judge：GPT-5.5（xhigh）、Claude Opus 4.6/4.7/4.8（max effort）。只读工具，pre-tool hook 屏蔽人工标签。无训练。
- 关键结果：
  - 类别级准确率 0.75–0.80，GPT-5.5 κ=0.76；失败模式级准确率 0.62–0.72（表 2）。
  - judge 之间最高 κ=0.84（Opus 4.6 vs 4.8，图 3）。
  - 选择性投票：≥3/4 一致时覆盖 90%、精度 0.83；4/4 一致时覆盖 68%、精度 0.96（表 4）。
  - 主要错误类型是把 harness/环境缺陷误判为模型问题（附录 A.2 的 GAIA2 邮件案例）。
- 局限：作者承认分类是描述性的，不估计频率；标签依赖证据是否完整；judge 精度有限，集成后覆盖率下降。我看到的问题：
  - **没有给出"由谁修更划算"的任何依据**。fault side 只说明"修哪里"，不涉及修复成本、可学性或部署代价。
  - 规则"更强的模型能避免 → 模型侧"会把绝大多数失败判给模型（36/41），这跟**当前学生**能否学会无关。
  - 40 个例子只为演示覆盖面，作者明确说不能用来估计流行度。
- 与 v0.3 的关系：
  - **C1（MSH）**：重合度低。"最早不可恢复失败"与 v0.3 的决定性步概念相近，但这里靠人工或 LLM 判断，没有环境反事实验证。v0.3 写决定性步时应引用 Barke et al. 2026 与本文作为定义来源，并强调 v0.3 是经反事实验证的。
  - **C2（分流）**：重合度中。本文提出了与 C2 同一个问题（失败该交给后训练还是 harness），但决策依据是责任归属，不测量可学性，也不测量可部署性。v0.3 的差异很清楚：同样是"模型侧"的失败，v0.3 还会按 κ̄_c 再分成"学得会→内化"和"学不会但可部署→外化"。本文的规则恰好说明了责任归属和修复去向是两回事。
  - **C3（三方系统）**：无重合。
  - 可借用：41 种失败模式和交互边可以作为 v0.3 §5.1 失败聚类的初始类目，或作为聚类结果的可解释标签；10 条消歧规则可以直接放进定位器 prompt；选择性投票（≥3/4）可用于定位器的置信过滤。
  - 作为 baseline：可以做一个"责任归属路由"弱基线：fault=MODEL 的簇一律内化，fault=HARNESS/TOOL 的簇一律外化，与 κ̄_c 路由对比。实现成本低，用一个 judge 加本文附录 B 的定义即可。
- 原文关键句：
  - "a failure is model-side when a more capable model could have prevented it or recovered from it."（§7）
  - "The taxonomy is descriptive rather than quantitative: it organizes failures and assigns responsibility but does not estimate their relative frequency."（Limitations）

---

## 2609.11677 ECDYSIS: Efficient and Effective Training of Runtime Harnesses for LLM Agents（Ecdysis）

- 基本信息：arXiv v2 2026-09-20 / 中科院成都计算所、国科大、北理工、北工大等 / 代码 `https://github.com/cuiyu-ai/Ecdysis`
- 问题与动机：失败驱动的 harness 进化把每个失败都当作改 harness 的证据。但失败可能来自模型局限，这时改 harness 属于"模型特定迁就"（MSA），会把 harness 绑定到当前模型、损害泛化。只有 harness 本身的缺陷才需要"harness 级修复"（HLR）。
- 方法：
  1. 概念分解：一轮 harness 更新 ΔH = t·ΔH_MSA + (1−t)·ΔH_HLR，t 是 MSA 决策的比例（§3.1）。
  2. **批级失败聚合**：f_λ(τ)=I[S(τ)<λ] 判失败；把失败记录分组，**优先覆盖 ≥2 个不同任务的组**，单任务组只作辅助证据（§3.3）。每轮只调用一次 coding agent。
  3. **FDCR 协作细化**：Analyst、Critic、Engineer 三个角色共享对话记录迭代 K 轮，Moderator 汇总成修改规格，再交给 coding agent 实现（§3.4）。Critic 专门检查"触发条件过宽、误拦合法行为、违反运行时契约、在已成功任务上回退"。
  4. 接受规则：J_train(H^c) > J_train(H_{i−1}) 才接受，严格大于，无置信区间（算法 1）。最多三轮候选生成（附录 C）。
  5. **MSA/HLR 的区分方式**：事后人工审计每个独立修改决策（附录 A）。MSA = 通过提示、恢复步骤、额外约束、动作门控等弥补当前模型在理解、规划、动作选择、执行或停止决策上的不足；HLR = 环境规则或执行证据表明解析、状态维护、接口语义、执行条件或反馈呈现有错，修改直接修复运行机制。由 5 位人类专家（均为作者）独立标注、多数投票。**这个区分只用于评估，不在进化循环里使用。**
- 实验设置：任务模型 Qwen3-8B/14B/32B、MiniMax-M2.7（230B）、Llama-3.1-8B，均走 API、温度 0。进化只用 Qwen3-8B，得到的 harness 直接复用到其他四个模型。coding agent 为 OpenCode + DeepSeek-V4-Pro。数据：τ²-Airline、τ²-Retail、AgentBench。harness 框架 Life-Harness。基线：Direct、Human-Aug.（人工优化 harness，也是三种进化方法的起点）、Self-Evolution（逐实例串行修改）。模型冻结，无训练。
- 关键结果：
  - 表 1（15 个模型×数据集组合平均）：Direct 36.33 / Human-Aug. 60.22 / SE 58.67 / Ecdysis w/o FDCR 64.56 / w/ FDCR 69.56。
  - MSA 比例（§6.2、附录 A）：SE 60.0%；**Ecdysis w/o FDCR 75.61%（比 SE 更高）**；w/ FDCR 45.45%。作者结论："recurrence alone is insufficient for reliably distinguishing recurring model limitations from harness deficiencies"。
  - 训练时间加速 1.42×–3.23×（w/o FDCR），1.30×–1.84×（w/ FDCR）（表 4）。
  - 表 5：用 5 个精选任务训练（Reduced）得 71.67%，成本 $0.291；Full 75.00%，$5.763；随机 5 个任务 65.00%。
  - MSA 案例：SE 把退款目标全局限制为原支付方式，删掉了政策允许的礼品卡选项（附录 B diff）。这是 harness 收窄合法动作空间的具体例子。
- 局限：作者承认 MSA 只能缓解不能消除；FDCR 增加进化期开销。我看到的问题：
  - 进化中真正起作用的区分器是 FDCR，也就是 LLM 多角色讨论，不是复现频率。
  - MSA/HLR 只在事后人工标注，进化过程本身不用这个标签。
  - 作者自己也说 MSA 类支持"可以有效且跨任务复用"，但没有区分有益的 MSA 和有害的 MSA。
  - 没有任何模型训练，"由模型学会"这条路不存在。
- 与 v0.3 的关系：
  - **C1（MSH）**：无重合。
  - **C2（分流）**：重合度中。本文回答"失败该不该变成 harness 修改"，只有"改 harness / 不改"两个出口。v0.3 的外化分支（κ̄_c 高、可部署 → 做成 harness 组件）**正是 Ecdysis 所说的 MSA**。审稿人可能引用本文质疑：外化"学不会的能力"会把 harness 绑定到当前模型、损害跨模型泛化。v0.3 的差异有两点：MSA 在 v0.3 里是有意的、暂时的托底，模型学会后剪掉；外化前必须通过 D1–D4 可部署性检验和 Ĝ^ext 置信区间。建议 v0.3 在 §5 正面引用 MSA/HLR 区分，把 v0.3 写成"受控、可回收的 MSA"。
  - **C3（三方系统）**：重合度低。本文没有模型更新。退款限制案例可以支撑 v0.3 §6.4 剪枝"降低 harness 限制模型已有能力的风险"的动机。
  - 可借用：MSA/HLR 的人工审计标准（附录 A）可用来给 v0.3 外化组件打标签，报告"外化组件中 MSA 占比"以及"剪枝主要剪掉的是 MSA"；跨模型复用协议（只用一个模型进化、在 5 个模型上测）可用来检验外化组件的泛化性；Critic 的四类检查可放进 §5.4 的组件准入审计。
  - 作为 baseline：可作为部署 harness 侧"跨任务复现 + 多角色讨论"的进化器基线，替换 v0.3 步骤 4 中的常规搜索。代码已开源。
- 原文关键句：
  - "recurrence provides an efficient mechanism for selecting failure evidence, but recurrence alone is insufficient for reliably distinguishing recurring model limitations from harness deficiencies."（§1）
  - "the evolution agent removes a legitimate action option to avoid a specific model error, replacing a conditional decision that should be made by the model with a global harness-level prohibition."（§6.2）

---

## 2610.22791 Self-Evolving Coding Agents via Harness-Policy Optimization（Self-HPO）

- 基本信息：arXiv v1 2026-10-16 / Microsoft Research、UVA、CMU / 代码 `https://github.com/MSR-Orchard/Self-HPO`，模型 `https://huggingface.co/self-hpo`
- 问题与动机：为某个 checkpoint 调好的 harness 不一定针对更新后策略的失败模式；固定 harness 下训练的策略只能从该 harness 引出的轨迹中学习。已有联合优化依赖外部提议器。
- 方法：
  1. 交替进行 H-step（harness 搜索）和 P-step（RL）。**当前策略本身就是 harness 提议器**（算法 1）。
  2. **H-step 接受规则**：在搜索集 S_t 上评估当前对 (H_t, P_t) 得 v_0；做 K=6 次迭代，每次在当前最优 harness 上提出一个修订 H_t^k，在 S_t 上每题跑一次得 v_k，**只要 v_k > v_best 就替换**。没有置信区间，也没有留出集（算法 1 第 3–8 行、附录 A）。
  3. **提议器只能加不能删**：系统提示要求"Keep every method of the parent harness verbatim and add exactly one new mechanism"（附录 D 图 7）。搜索流程还会检查候选是否保留了父 harness 的全部方法。
  4. 提议器能看到搜索集任务的**参考修复（reference fixes）**和诊断（覆盖缺口、精度缺口、提交丢失、参考修复类型），但被禁止把参考补丁或任务特定事实注入 agent 上下文。
  5. **演化搜索集**：S_0 是从训练集随机抽的 300 题；之后的 S_{t+1} 是上一个 P-step 中所有 rollout 都没解出的题（§2.2、附录 A）。当难题集在两轮之间稳定时停止，实际做了 2 轮。
  6. P-step：GRPO + BAR（每题 8 条 rollout 中选 4 条组成成功率在 0.25–0.75 的平衡组），每个 P-step 50 次更新，学习率 1e-6，无 KL（附录 A）。
- 实验设置：Qwen3.5-35B-A3B，种子 harness 为 mini-SWE-agent，训练集 2,484 题（SWE-rebench、SWE-rebench V2、Scale-SWE），8×B200。评测 SWE-Verified 500 题、SWE-Multi 300 题、SWE-Pro 642 题，avg@3。基线：RLVR（只训策略）、Self-Harness（只改 harness）；外部模型设置下有 SFT（蒸馏 Opus 4.8 轨迹）、Meta-Harness、HPO（Opus 4.8 作提议器）。
- 关键结果：
  - 表 1：三基准平均 Base 57.8 → Self-HPO 64.8（SWE-Verified 61.0→69.5）；RLVR 61.9；Self-Harness 60.1；HPO（Opus 4.8 提议）66.3；SFT 54.6，在 OOD 上低于 Base。
  - **表 3，"组件与基线配对仍保留增益"的具体实验**（SWE-Verified，3×3 交叉评测，行为 harness，列为策略）：
    - H0P0 61.0 / H0P1 61.7 / H0P2 64.4
    - H1P0 64.3 / H1P1 67.8 / H1P2 68.1
    - H2P0 64.5 / H2P1 68.6 / H2P2 69.5
    - 作者结论：H2 单独 +3.5，P2 单独 +3.4，合计 6.9 < 联合 8.5，交互项 +1.6。
    - 我补充的观察：**P1 放回 H0 只剩 +0.7**，第一轮策略增益大多依附于 H1；到第二轮 P2 放回 H0 才保留 +3.4（占联合增益的 40%）。
  - 表 2 消融：固定搜索集 −1.5；P-step 改 SFT −4.4，改 RFT −1.1；自提议比 Opus 4.8 提议 −2.1。
  - 图 4：pass@8 80.0→84.8；Resolved 组（Base 全对的题）pass@1 −2.2。
  - 案例（图 5、8、9）：优化后的 harness 只覆盖 `step()`，新增四个检查（预算告警、空补丁守卫、契约核对、git diff 回退）。
- 局限：作者没有单独的局限节。我看到的问题：
  - **没有任何"模型学会后精简或删除 harness 组件"的机制**。提议器约束要求只能追加，harness 单调增长。
  - H-step 每题只跑一次、用严格大于判定，噪声大。
  - 只做了 2 轮、1 个模型；提议器能读参考修复，算是特权信息。
  - "Resolved 组下降 2.2"说明新增的检查对已经会做的题有副作用，作者没有分析是哪个组件造成的。
- 与 v0.3 的关系：
  - **C1（MSH）**：重合度低。harness 消息（预算告警、空补丁守卫）在 RL 期间作用于整条轨迹，训练数据中保留了这些消息，属于 v0.3 表 1"帮助保留在训练数据中"的一类。
  - **C2（分流）**：重合度低。没有内化/外化的决策：每个 H-step 提的组件都留在 harness 里，P-step 训练什么由 RL 决定。
  - **C3（三方系统）**：重合度中。
    - "转移搜索预算"（v0.3 §6.4 机制三）与 Self-HPO 的演化搜索集很接近：二者都把 harness 搜索投向模型还没学会的部分。差异在于 Self-HPO 按"RL 中从未解出的任务"选题，v0.3 按画像中"去向 = 外化/暂缓"的簇分配预算，而且会排除已内化的簇。
    - "学会即剪枝"和"重试被拒组件"在 Self-HPO 中都没有，且其设计明确禁止删除父 harness 方法。这条可在论文中直接作为对比。
    - Self-HPO 的 2 轮 3×3 交叉评测已经比 v0.3 计划的 2×2 更完整，v0.3 应至少做到同等粒度（每轮 H_i × P_j）。
  - 可借用：3×3 交叉评测表和交互项计算方式；提议器 prompt 的"诊断字段"写法（覆盖缺口、提交丢失等）；"Resolved 组 pass@1 下降"这种按难度分组报告副作用的方式，可用于剪枝前后的对比。
  - 作为 baseline：应作为 C3 的主要协同进化基线。实现：在 AppWorld 上用学生自身或 GEPA 式反思当提议器，每轮只追加一个机制，搜索集取上一轮训练中从未成功的任务，模型更新用 v0.3 的 SFT。重点对比"只追加"与"追加 + 剪枝 + 重试"在 J(θ,H)、harness 长度、Resolved 组副作用上的差别。
- 原文关键句：
  - "Keep every method of the parent harness verbatim and add exactly one new mechanism."（附录 D 图 7）
  - "Applying H2 to the base policy improves resolve rate from 61.0% to 64.5%, while deploying P2 under the seed harness reaches 64.4%."（§3.4）

---

## 2610.36469 CoHARL: Co-Evolving Agent Policies and Executable Harnesses with Reinforcement Learning（CoHARL）

- 基本信息：arXiv v1 2026-10-27 / UNC Chapel Hill、RIKEN、Cisco / 代码：无。Reproducibility Statement 写明"A complete versioned artifact bundle is not included with this manuscript."
- 问题与动机：先搜 harness 再做 RL，无法响应训练后期才暴露的 harness 缺陷；冻结策略又不能从修订后的接口中学习。作者主张在 RL 全程让 harness 随策略变化。
- 方法：
  1. **一个共享策略加一个 harness 种群**（容量 8，每步 6 个 slot）。调度器把每步的 rollout 分配到种群成员上，所有 rollout 共同更新同一个策略。组内优势只在同一（任务, harness）对内中心化（Eq. 3）。
  2. **种群更新**（§3.2、附录 C.1）：
     - 提议器（Claude Opus 4.7）读父 harness 源码、当前策略在父 harness 下的成功/失败轨迹摘要、Pareto 档案和同轮被拒尝试，每次最多提 2 个候选。它可以改 prompt、parser、tool handler 和 rollout 循环，但不能改训练框架和动作格式族。
     - SWE 候选先做契约检查，再进入池内试用；TB-2 还多一步冒烟测试和 20 题验证。通过的候选在**步边界**进入种群，有强制试用次数和最少使用次数保护。
     - 调度、淘汰和父代选择都按难度校正分数 g_h = EWMA[r − b_x]·w_x，再减去 LCB 惩罚 c/√max(n_h,1)（Eq. 5）。作者说明这是启发式分数，不是统计置信区间。
     - 被淘汰的版本仍保留在 accuracy–token 成本的 Pareto 档案里，供提议器参考，但不能再当父代。
     - 提议节奏：phase A 每 4 步、phase B 每 8 步；种群少于 4 个时缩短到每 2 步。
  3. 命题 1：K 条独立二值 rollout 中出现非均匀组的概率 ρ_K(p)=1−p^K−(1−p)^K；p 很小时 ρ_K≈Kp。所以改进接口可以让难题上出现更多有对比的组（附录 A）。
  4. 评测完整性：种子 harness 关闭隐藏测试注入，审计门拒绝试图恢复访问的提议（主实验 5 个被接纳的 harness 无泄漏；另一次搜索中 6 个提议全部被拒，附录 B）。
- 实验设置：Qwen3.5-35B-A3B，rank-32 LoRA，SkyRL，GRPO（DAPO 非对称裁剪 [0.80,1.28]），150 步、每步 48 条 rollout。训练集为 2026 年前的 SWE-rebench 任务，评测用 2026 年 3 月后的 110 题，avg@3。迁移测 SWE-bench Verified 500 题，另训一个 TB-2 agent。基线：Meta-Harness（复现，冻结策略）、Plain GRPO（固定 SWE-mini）。
- 关键结果：
  - 表 1（SWE-rebench 110 题）：Base 17.3 / Meta-Harness 21.2 / Plain GRPO 20.3 / CoHARL 27.6。
  - 表 2（SWE-Verified）：44.2 / 52.0 / 49.8 / 59.8。
  - 表 3（TB-2）：Base 26.6 / Meta-Harness 33.7 / CoHARL 36.8。
  - 表 4（30 步预算匹配消融）：full 25.5；固定 harness 20.0；去档案 20.0；去轨迹 20.9；先搜再训 22.7；**单 harness 交替 19.1**（比固定 harness 还低）。
  - 附录 G 描述性交互项 I = S_joint − S_harness − S_RL + S_base：SWE-rebench +3.4，SWE-Verified +2.2，TB-2 −4.5（TB-2 的协议不匹配）。
  - 附录 D：36 个调度步内观察到 14 个 harness 版本，事件计数为提出 12、暂存 8、接纳 8、淘汰 8。
- 局限（附录 E，作者承认）：单一模型设置、单次训练，无置信区间，总算力没有完整对比；重复验证可能使 harness 选择过拟合；策略更新会让档案分数过时；**"We do not separately measure the effects of proposer quality or policy gains under a common harness."** 我看到的问题：
  - 主表没有"RL 后策略 + 种子 SWE-mini"这一格，**没有把增益放回原始 harness 检验**。唯一相关的数据是训练期在固定基线 harness 上的 32 题开发监控（步 60/70/80/90 分别为 25%、18.75%、25%、3.125%，附录 D），作者明确不把它当作测试结果。
  - 淘汰只依据性能分数，与"策略是否已经学会该 harness 所补的东西"无关。
- 与 v0.3 的关系：
  - **C1（MSH）**：无重合。命题 1 与 v0.3 修复距离里的"稀有度"项可以对照：二者都在讨论"学生自己采样出成功的概率"。
  - **C2（分流）**：无重合。种群里每个 harness 都是完整程序，不存在"某个能力缺口交给谁"的决策。
  - **C3（三方系统）**：重合度中。
    - 档案保留被淘汰版本的历史记录，提议器能看到，这与"重试被拒组件"有一点相似。但 CoHARL 明确说档案分数是历史分数，不会在新策略下重新评估，被淘汰的版本也不能再当父代。所以 CoHARL 没有 v0.3 机制二那种"模型变强后重新评估被拒候选"。
    - 种群淘汰是一种删除，但删的是整个 harness 版本，依据是表现差，不是"已被模型学会"。这与组件级的"学会即剪枝"不同。
    - 单 harness 交替（A5）最差，作者归因于"替换唯一接口会突然改变数据和奖励分布"。v0.3 每轮剪枝或加组件也是替换唯一部署 harness，存在同样风险，值得在 §8 风险中写明。
  - 可借用：交互项 I 的定义与 v0.3 的 I_t 一致，可以直接引用为先例；LCB 加强制试用加最少使用次数的调度规则，可用于部署 harness 候选的在线试用；隐藏测试泄漏审计门的做法可补充 v0.3 §5.4 的泄漏审计。
  - 作为 baseline：可选，做成"种群式部署 harness + 共享学生"变体；成本较高，且没有开源代码。更实际的做法是在相关工作中把它作为"增益未放回原始 harness 检验"的例子。
- 原文关键句：
  - "We do not separately measure the effects of proposer quality or policy gains under a common harness."（附录 E）
  - "Such replacements may abruptly shift both the training data distribution and the reward distribution, potentially disrupting policy optimization."（§4.3）

---

## 2610.25078 When Harnesses Evolve, Which Models Should Follow?（CoEvo-RSI）

- 基本信息：arXiv v1 2026-10-18 / 新加坡国立大学、A*STAR、商汤 / 代码 `https://github.com/SuJQ0722/CoEvo-RSI`，模型 `https://huggingface.co/collections/nullptr04/coevo-rsi`
- 问题与动机：协同进化中，进化后的 harness（body）可能要求模型（brain）没学过的行为，也可能限制模型已有的能力。作者称之为 brain–body mismatch。只沿用最新一代的模型和 harness 会错过历史上更匹配的组合。
- 方法：
  1. **形式化定义**（§1 的 Problem Definition 框）是文字定义：当 H_t 要求的行为偏离 θ_t 学到的行为，**或**当 H_t 限制 θ_t 已有能力的使用时，(H_t, θ_t) 存在 brain–body mismatch。没有给出数学形式。目标仍是 J(H,θ)=E_x E_τ[s(x,τ)]（Eq. 1）。
  2. **唯一的量化指标 TIMR**（Eq. 5）：TIMR(H,θ) = Σ_τ Σ_u v_{τ,u} / Σ_τ n_lm(τ)，v 标记调用不存在的工具、违反接口契约或输出格式错误的模型轮次；即使后来恢复，也按一次违规计。附录 B 明确说：TIMR 只覆盖可观察的接口违规；"harness 低估或限制已学能力"的情况可能整条轨迹都是合法调用，需要用任务结果和检查 harness 提供的信息与动作来评估，**论文没有给出这部分的度量**。
  3. **harness 继承**（§3.2）：Curator 读档案索引，产出证据 e_t 和 K 个修改假设；K=8 个编辑器各自从档案中**选一个历史 harness 作基底**（不一定是当前在任的），再融合其他历史设计。meta-agent 的 prompt 要求把失败分为"harness 可解决 / 模型能力受限 / 外部或数据"三类（附录 E Prompt A），并且"Make at least one executable Python change"。
  4. **模型继承**（§3.3）：对每个子代 harness，meta-agent 直接给出权重 α，选择单个历史 checkpoint（α 为 one-hot）或用 TIES-Merging 合并多个；依据是该 harness 下的任务表现和 TIMR。在验证集 V 上取最优对（Eq. 12），然后在该 harness 下对选中模型做拒绝采样 SFT。
  5. **晋升规则**（Eq. 13）：在 {p_t, p̄_t, p_t^+} 中按验证分选择，增益必须大于 δ_prom，否则保留在任对。δ_prom 取值未在文中找到。所有结果，包括失败的修改，都写入档案。
- 实验设置：Qwen3.5-9B（思考模式），meta-agent 为 Codex 中的 DeepSeek-V4.1-Flash，10 轮，每轮 K=8，全参 SFT 1 epoch、学习率 5e-6，4×H100。三个领域：多智能体失败归因（训练 3,400，验证 200，OOD 测试 Who&When Hand/Algo、Who&When Pro、TraceElephant）、角色感知 text-to-SQL（RBAC Spider，BIRD 作 OOD）、HomeBench 智能家居。基线：直接调用大模型、harness 增强系统、Meta-Harness/Self-Harness、GRPO/GSPO（初始 harness 下训练）、HarnessForge。
- 关键结果：
  - 表 1：Who&When Hand 的 Who 准确率 68.39，When 29.31；TraceElephant Who 70.78（DeepSeek-V4-Pro 为 56.62，+14.16）；Who&When Algo 的 Who 62.17，低于 DeepSeek-V4.1-Flash 的 68.25。
  - 表 2：RBAC Spider Safe-EX 80.85，违规率 1.57%；BIRD Safe-EX 60.15，低于多个 harness 增强基线（如 OpenCode 74.86）。
  - 表 3：HomeBench VM 成功率 75.51（基模 10.91）。
  - 消融（§4.3，图 4，Who&When Algo）：Harness-only 10 轮中有 8 轮 TIMR>1%，完整方法 ≤0.22%；Model-only 的 TIMR 接近 0，但 SA ≤35%；Latest-only 在第 4 轮退步，最终 SA 最低。完整方法在第 6、8 轮复用第 4 轮的权重，AA 达到 61.11 和 61.90。
  - 图 8（RBAC，harness×checkpoint 的 TIMR 矩阵）：所选对的归一化 TIMR 均值从第 1–3 轮约 0.72 降到第 6–10 轮 0.13；10 轮中 7 轮选中了当时 TIMR 最低的 checkpoint；第 10 轮复用第 3 轮 checkpoint，它在 harness 4–9 下 TIMR 为 0.54–1.00，在最终 harness 下为 0.02，并取得全程最佳 Safe-EX 80.85。
  - 附录 A.5：10 轮总采样比一次 RL 少 8.5%，SFT 用了 39,395 条轨迹（RL 样本量的 48.3%）。
- 局限：作者承认 TIMR 不完整刻画 mismatch；进化后的模型–harness 对针对任务族定制，不保证跨领域迁移（§4.2 "RSI or overfit?" 框）。我看到的问题：
  - **"harness 限制模型已有能力"只出现在定义里，没有度量，也没有对应机制**。处理 mismatch 的方式是重新选择历史 checkpoint 或历史 harness 基底，不是从 harness 中删除组件。编辑器可以选更早、更简单的基底，相当于隐式回退，但触发条件不是"模型已学会"。
  - 没有报告进化后 checkpoint 在初始 harness 下的任务分。图 8 的交叉矩阵只有 TIMR，不是任务分。
  - 失败三分类（harness 可解决 / 模型能力受限 / 外部）由 meta-agent 判断，结果不进入任何统计或路由规则。
- 与 v0.3 的关系：
  - **C1（MSH）**：无重合。
  - **C2（分流）**：重合度低到中。meta-agent prompt 里的三分类与 v0.3 的分流问题相同，但它是 LLM 的一步推理，只影响 harness 编辑方向，不决定什么交给训练（SFT 一律用所有被验证接受的轨迹）。可作为 v0.3 §5.3 D3 方案的又一个先例。
  - **C3（三方系统）**：重合度中。
    - "harness 限制模型已有能力"是 v0.3 §6.4 剪枝动机的引用来源。v0.3 的差异在于给出了具体机制（κ̄_c 触发 + 消融 Δ^prune），而 CoEvo-RSI 只有定义。
    - 档案保存失败的修改、编辑器可以从任意历史 harness 起步、模型可以复用历史 checkpoint，这与"重试被拒组件"部分重合：旧设计可以在新模型下被重新拿出来。差异在于 CoEvo-RSI 的复用由 meta-agent 自由决定，没有"相关簇 κ̄_c 下降"或"模型版本更新"这样的显式触发，也没有按组件级别记录"当时因模型用不好而被拒"。
    - 反方向（为新 harness 挑旧模型）是 v0.3 没有的，可以作为 v0.3 的扩展或对照。
  - 可借用：TIMR 便宜，可直接作为 v0.3 部署 harness 改动（加组件、剪枝、重试）的副作用监控指标；harness×checkpoint 交叉矩阵的画法，可以换成任务分 J 来实现 v0.3 的 2×2 或 n×n 交叉评测；晋升规则"增益大于 δ_prom 才替换"与 v0.3 的置信区间规则可以互相对照。
  - 作为 baseline：可选。若做，可用"Latest-only vs 历史继承"作为 v0.3 剪枝与重试机制的对照：v0.3 的重试被拒组件是否比 CoEvo-RSI 式自由历史复用更有效。代码已开源，但领域不同（无 AppWorld）。
- 原文关键句：
  - "a pair (H_t, θ_t) exhibits brain–body mismatch when the behaviors required by H_t diverge from those learned by θ_t, or when H_t restricts the use of capabilities already present in θ_t."（§1 Problem Definition）
  - "The broader problem definition also covers learned capabilities that a harness underuses or constrains. Such cases can produce valid tool calls throughout an unsuccessful trajectory"（附录 B）

---

## 本组小结

### 对 v0.3 创新性的威胁（按严重程度排序）

1. **COVE 的记忆释放已经是"经消融验证的学会即剪枝"（威胁 C3 机制一，也削弱 C2"剪枝经消融验证"这一差异点）。** 训练后对每条 stable 记忆做"含 / 不含"的留出 A/B，满足"训练后 Δ_j 低于阈值且训练前效用为正"就停止检索（§4.4.2）。v0.3 §3.4 写"剪枝和重试被拒组件在表 3 的系统中没有"，字面上成立，原因是表 3 没有收录 COVE。审稿人会指出这一点。v0.3 剩下的差异是：剪的是可执行组件而非检索记忆；由簇级 κ̄_c 下降触发并按来源定位，不是训练后全量 A/B；有置信区间规则。论文里应把 COVE 写成剪枝的直接前作。
2. **COVE 与 C2 的问题表述几乎相同。** "记什么、内化什么"加上三通道路由，v0.3 已经认识到这一点。本次核实后需要修正一处：COVE 的路由器按任务实例、读执行反馈输出通道，知识类型是另一个 judge 对记忆条目的标注。v0.3 剩下的差异是：κ̄_c 实测可学性（COVE 完全没有实测）、簇级决策、可部署性检验、外化对象是可执行组件。COVE 路由省了 84% 训练 token，但平均分比 Always-Both 低 4.0 分（表 3）。v0.3 需要证明实测 κ̄_c 能同时省算力且不掉分，才能说明"实测"比"判断"更有价值。
3. **Self-HPO 的演化搜索集与 C3 机制三"转移搜索预算"基本相同。** 都是把 harness 搜索集中到模型还没学会的部分（RL 中从未解出的题），消融有 +1.5 的证据。v0.3 的差异只剩粒度（簇 vs 任务）以及显式排除已内化簇，属于小改进，建议不再把机制三列为主要新意，改为"沿用并细化"。
4. **Ecdysis 把 v0.3 的外化分支定义为有害的 MSA（威胁 C2 外化分支的合理性）。** "学不会但可部署 → 做成 harness 组件"正是 MSA。Ecdysis 用退款限制案例展示了 MSA 收窄合法动作空间、损害跨模型泛化。v0.3 必须说明外化组件为什么不会出现这个问题：可回收、过了可部署性检验、需报告剪枝率。
5. **CoEvo-RSI 的历史复用与 C3 机制二"重试被拒组件"部分重合。** 失败修改入档、编辑器可以从任意历史 harness 起步。差异是 v0.3 有显式触发（κ̄_c 下降或模型版本更新）和组件级的被拒原因记录。威胁程度中等。
6. **C1 基本未受威胁。** 本组没有工作在单步上选择帮助量。"决定性步"的定义可以追溯到 Barke et al. 2026 和 Model or Harness? 的"最早不可恢复失败"，需要引用；v0.3 的反事实验证仍然是差异点。

### 最值得借用的

- COVE 的双条件剪枝（训练前有正效用、训练后效用消失），以及 Plateau ∨ DataSufficient ∨ ColdStartFailure 作为"暂缓"簇的重评规则。
- Self-HPO 每轮 H_i × P_j 的 3×3 交叉评测和交互项。CoHARL 附录 G 用了同一个交互项定义，可作为 v0.3 I_t 的先例。
- Ecdysis 附录 A 的 MSA/HLR 审计标准：给外化组件打标签，报告"剪枝剪掉的主要是 MSA"。Ecdysis 的"单模型进化、多模型测试"协议可用来检验外化组件的跨模型泛化。
- CoEvo-RSI 的 TIMR：作为部署 harness 每次改动的廉价副作用监控。
- Model or Harness? 的 41 类失败模式和 10 条消歧规则：作为失败聚类的初始类目和定位器 prompt 素材。

### 发现的 v0.3 方法缺陷或需补的点

1. **剪枝的前提可能被训练数据破坏。** §6.7 例子里，第 2 轮训练数据在 H_1 下生成，规则 A 的文本就在上下文里。模型学到的可能是"看到规则 A 才查文档"，而不是"查文档"这个习惯本身。COVE 的反背诵实验说明，模型会依赖训练时上下文里的内容。建议：为将来要剪掉的组件生成内化数据时，按 MSH 拼接的思路把组件 j 注入的文本从训练上下文中去掉；或者在剪枝消融前先测"去掉 j 后该簇的行为恢复率"。
2. **Self-HPO 的数据提醒：第一轮的策略增益大多依附于当轮 harness。** 表 3 中 P1 放回 H0 只剩 +0.7，到 P2 才保留 +3.4。v0.3 的 J(θ_t,H_0) 强制报告是对的，但应预期前几轮这一项可能接近 0，Go/No-Go 标准不宜设在第 1 轮。
3. **每轮替换唯一的部署 harness 有分布突变风险。** CoHARL 的单 harness 交替（A5）比固定 harness 还低（19.1 vs 20.0）。v0.3 步骤 4 在一轮里同时剪枝、加组件、重试，建议在 §8 风险中写明，并考虑每轮限制改动数。
4. **外化的跨模型副作用目前不在任何指标里。** J(θ,H) 只针对当前学生。建议加一项：外化组件在另一个模型上的效果，或者 MSA 占比。
5. 待查线索（本组未读，CoHARL 表 8 提到）：**HarnessBandit（Wei et al. 2026a）用"learnability and transferability signals"在给定 harness 集合上调度**，可能与 C2 的"实测可学性"重合，需要尽快核实；EvoTrainer（Chen et al. 2026a）有"promotion, pruning"，针对的是训练侧配方，也需要确认。

### v0.3 §3 对比表需要更正的单元格

**表 2**

| 行 | 列 | 原文 | 建议改为 |
|---|---|---|---|
| COVE | 决策依据 | LLM judge 按知识类型（易变 / 稳定 / 策略）路由，加平台期等触发条件 | LLM judge 读任务描述和执行反馈（状态、分数、诊断消息），按**任务实例**输出 harness_only / parametric_candidate / hybrid；知识类型由另一个 judge 给记忆条目标注，只用于反背诵和释放资格；训练触发条件为 Plateau ∨ DataSufficient ∨ ColdStartFailure |
| COVE | 学会后是否回收 | 是：训练后不再需要的记忆条目标记为已内化，停止检索 | 是，**经留出集 A/B 消融**：训练后 Δ_j 低于阈值且训练前效用为正才释放；只对 stable 条目，volatile 永不释放（无置信区间，阈值未给出） |
| Ecdysis | 决策依据 | 跨任务复现频率 | 跨任务复现（覆盖 ≥2 个任务的失败组优先）加 FDCR 多角色 LLM 分析；作者消融显示只用复现时 MSA 比例从 60.0% 升到 75.61%，降到 45.45% 主要靠 FDCR；MSA/HLR 只在事后人工审计中使用 |
| Model or Harness? | 决策依据 | 41 类失败模式，标注交互边与 fault side | 可补充：fault 规则是"更强的模型能避免即为模型侧"（41 类中 36 类归模型），与当前学生能否学会无关 |
| MSH（本文） | 学会后是否回收 | 是：消融验证后剪枝 | 措辞保留，但不能再作为相对 COVE 的差异；差异应改写为"组件级、由 κ̄_c 触发、置信区间判定" |

**表 3**

| 行 | 列 | 原文 | 建议改为 |
|---|---|---|---|
| Self-HPO | 增益是否放回原始 harness 检验 | 是（论文称各组件与基线配对仍保留增益） | 是，已核实（表 3 的 3×3：H0P0 61.0，H0P2 64.4，H2P0 64.5，H2P2 69.5；但 H0P1 只有 61.7） |
| Self-HPO | 模型进化对 harness 的作用 | 训练中未解决的难题作为下一轮 harness 搜索集 | 可补充：更新后的策略成为下一轮提议器；提议器被约束为"保留父 harness 全部方法、只追加一个机制"，harness 只增不删 |
| CoHARL | 增益是否放回原始 harness 检验 | 未核实 | **否**（主表没有"RL 策略 + SWE-mini"这一格；附录 E 写明未在共同 harness 下单独测策略增益） |
| CoHARL | 各方共享的信号 | RL 回报 | 任务奖励（SWE 含过程奖励塑形）+ 难度校正的 harness 分数（LCB）+ accuracy–cost Pareto 档案 |
| CoEvo-RSI | 增益是否放回原始 harness 检验 | 未核实 | **否**（未报告进化后 checkpoint 在初始 harness 下的任务分；图 8 的 harness×checkpoint 交叉只有 TIMR） |
| CoEvo-RSI | 模型进化对 harness 的作用 | 按 brain–body mismatch 选历史 harness 与 checkpoint | harness 由在任对的验证失败驱动，编辑器自选历史基底；为每个子代 harness 按验证分和 TIMR 选择或 TIES 合并历史 checkpoint，再做拒绝采样 SFT。"限制已有能力"只有定义，没有度量 |
| CoEvo-RSI | 各方共享的信号 | 档案 + 执行反馈 | 档案 + 执行反馈 + TIMR |
| （新增行）COVE | 全部列 | — | 进化对象：记忆库 + 权重；模型进化对 harness 的作用：训练后经 A/B 释放已内化的 stable 记忆；教学与部署分离：否；放回原始 harness 检验：未在文中找到；共享信号：judge 路由 + 留出集 A/B 分数 |

**表 1**：本组论文都不在表 1 中，没有需要更正的单元格。可选新增 COVE 一行：帮助作用位置为整条轨迹（检索记忆注入上下文），训练数据中**保留**帮助。

**§3.4 正文**（不属于表格，但同一节）："Ecdysis 用复现频率区分 harness 缺陷与模型局限"与 Ecdysis 自己的结论相反，应改为"Ecdysis 用跨任务复现筛选证据，再用多角色 LLM 分析区分"；"剪枝和重试被拒组件在表 3 的系统中没有"在加入 COVE 行后需要改写。
