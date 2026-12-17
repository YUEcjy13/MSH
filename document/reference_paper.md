# LAHE 参考文献综述（reference_paper.md）

> 版本 v1，2026-11-05。用途：作为 LAHE 设计方法、选择对比方法、引用理论的依据。
> 文献 35 篇，PDF 在 `rsi/paper/<类别>/`，索引见 [paper/README.md](../paper/README.md)。逐篇详细笔记（方法、公式、数字、出处页码）在 [reading_notes/](reading_notes/)：g1 核心协同进化、g2 协同进化与 AppWorld、g3 训练期脚手架、g4 提示与特权信息、g5 学生状态纠错（含 LEAP）、g6 学习效用、g7 教学理论与 GEPA。
> 本文数字都来自原文（笔记里有表号/节号）。"我们的判断"会单独标出，不与论文结论混写。

## 0. 文献范围与筛选

- spec 点名的核心工作：Yu et al.、HarnessAdapt-RL、HarnessRL、CoTrace、Co-Harness、WHALE、Harness-Zero、NICE、LESS、DAgger、OEC（Lauffer et al.）、GEPA、PAIRED、ALP-GMM、L2T、AppWorld。
- 补充检索（2025–2026），只收录与 LAHE 某个**具体机制**直接重合的工作：
  - 训练期支架撤除后的保留：HAT、PATS、SkillScaffold、CHART、Multi-Harness RL；
  - 用学习信号选 harness：HarnessBandit；
  - 按学生错误生成提示、特权信息迁移：HiLL、PSP、π-Distill、OPSD、Scaf-GRPO、SAGE、LEAP；
  - 学生状态纠错的预算与干预点：Few Teacher Steps、UOPD；
  - 学习效用打分与生成器优化：GradAlign、CROPI、Montessori-Instruct、DITS。
- 不收录：泛泛的 harness 自进化、prompt 优化、记忆/技能库工作（`/home/work/research/paper/` 已有 639 篇大集合，必要时去那里查）。

## 1. 一页结论：LAHE 各组件已被做到哪一步

| LAHE 组件 | 最接近的已有工作 | 它们已经做到的 | 仍然空着的地方（我们的判断） |
|---|---|---|---|
| H_serve 固定部署下评测 Δ_transfer | Harness-Zero、HAT、HarnessAdapt-RL（2×2）、CoTrace（2×2 + 外部 harness）、PSP、PATS、SkillScaffold | 撤除训练期支架后评测已是常规做法；HAT 做了 checkpoint × 4 个部署 harness 全矩阵 | 没有一篇以"固定一个 H_serve，比较多种训练期干预的 Δ_transfer，且对齐监督 token 与教师预算"为主指标 |
| LOHI：反馈粒度 | HarnessAdapt-RL（近答案 / 机制 / 通用三档）、Scaf-GRPO（knowledge/planning/solution）、SAGE（强度 0–3）、LEAP（特权程度 5 档） | 粒度阶梯、"最小够用粒度"、"按 p≈1/2 校准强度"、"特权程度呈倒 U"都已有 | 粒度按状态、按轮由学习信号选择；与恢复委托、观察呈现一起比较 |
| LOHI：按学生当前错误生成反馈 | PSP（AppWorld + Qwen3-4B）、HiLL、HarnessRL、PATS | 读学生失败轨迹 → 写反馈 → 训练 → 无提示评测，已在 AppWorld 上完成 | 都在**任务开头**注入、整条轨迹生效；没有在多轮失败状态处局部介入、回滚重放 |
| LOHI：错误恢复委托、观察呈现 | 无直接对应（HAT 有"控制职责内化"，属于整层增删） | — | 空白最大，但也最缺证据 |
| 学生状态纠错 / 在哪干预 | DAgger、OEC、Yu et al.、Few Teacher Steps、UOPD、Harness-Zero（PASS/REPLACE）、LEAP | 学生前缀 + 教师接管、单 turn 重写、按教师不确定度选步、同预算分配对照都已有 | "学生自己在提示下做对"与"教师替学生写"的对比没有人在同预算下做过 |
| F2S：转成 H_serve 合法监督 | Harness-Zero（动作空间对齐、隐私过滤、视角 mask）、HAT（cue dropout）、π-Distill（跨视角学生项）、LEAP（realizability 理论） | 基本思想与工程做法已有；LEAP 给了可实现性的理论界 | 可计算的逐样本合法性/可实现性判据；**反证**：PSP、Scaf-GRPO、SAGE 显示跨视角训练常常更差甚至崩溃 |
| VALU：−g_Rᵀg_H | NICE（公式逐项相同）、LESS、GradAlign、CROPI | 奖励梯度与数据梯度对齐选数据、随策略重算都已有 | 打分对象换成"一个 harness 编辑产生的 F2S 监督"，做配对边际 ΔU；六篇都没做"分数 vs 真实一步收益"的样本级相关验证 |
| 用学习信号评价/选择干预或 harness | SkillScaffold（似然比 U_grp）、HiLL（hint reliance ρ）、HarnessBandit（梯度 sketch 余弦）、HarnessRL（接受带）、PSP（⟨G₀,G_σ⟩，只用于分析） | 低成本的事前打分 + 弃权、梯度对齐选 harness、"帮得太多"上界都已有 | 参照方向取"H_serve 下独立参考任务的奖励梯度"，没有人用过；是否优于上述廉价信号无证据 |
| 用学习效用优化数据**生成器** | Montessori-Instruct（一步真实训练的影响 + DPO 训练教师）、DITS、SkillScaffold（Generator 用 U 作 GRPO 奖励） | "优化生成器优于只挑数据"已有消融 | 生成器是离散的训练期 harness，且受部署合法性约束 |
| 模型–harness 交替循环 | Co-Harness、WHALE、HarnessAdapt-RL、CoTrace、HarnessRL | 交替、接受规则、晋升、课程刷新都已有 | 不构成新意，只作为外环 |

**一句话概括**：LAHE 的每个单独组件都已有先例。仍然成立的是它们的一个特定组合：在多轮 agent 的**具体失败状态**上做**多类型**训练期干预，用**部署 harness 下的奖励梯度**挑选，再转成部署合法的监督。这个组合有没有价值，取决于两个尚无人验证的问题：(1) 这种选择是否比 SkillScaffold / HiLL / PSP 式的廉价信号更好；(2) F2S 转换后的数据是否不输给"保留提示直接训练"。详见 [历史评估 archive_method_docs/idea_assessment.md](archive_method_docs/idea_assessment.md)。

## 2. 按主题的证据梳理

### 2.1 训练期帮助能否在撤除后保留（对应 H_serve 与 Δ_transfer）

正面证据：
- **Harness-Zero**（2609.24974，AppWorld）：训练时审查 agent 对学生每步给 PASS / REPLACE，替换动作必须在固定的极简 harness 下可执行，再做 SFT。部署时去掉全部支架，Qwen3.5-9B SGC 26.8 → 58.9，超过挂着进化后 harness 的 48.2。
- **PATS**（2607.21419）：训练期 scaffold 部署时撤除，ALFWorld 撤除前后 SR 变化只有 +1.66 / −0.71 点。
- **SkillScaffold**（2610.18807）：无技能推理 ALFWorld 94.8，高于 GRPO 的 85.6，也高于推理时带技能的 SkillRL（91.2）。
- **PSP**（2609.29051，AppWorld + Qwen3-4B）：训练带逐任务指令，评测不带。八项均分 16.7，GRPO 10.6，base 4.4。
- **HAT**（2610.01235）：Layered 监督 + cue dropout + 退火课程，9B 在只有工具的 H1 下 +5.01 / +3.09。

负面或警示证据：
- **HarnessAdapt-RL**（2610.28069）Table 2：在固定 H0 下，HarnessAdapt-RL 只比 Skill-Mechanism 高 +0.7 [−0.9, +2.3]，不显著。换回 H0 后掉 4.8 / 7.7 / 4.7 点。tool/hook 进化的收益主要属于"模型+harness"这一对。
- **CoTrace**（2610.10426）§4.3：checkpoint 换到外部固定 harness 后增益基本消失。SWE-bench Lite 上 base 34.7%，SFT 24.7%，RL 36.7%（与 base 差异 p=0.52）。原文："Checkpoint-only gains largely disappear under a foreign runtime."
- **HAT** Table 4：带 harness 的整条轨迹直接 SFT（Direct），在 H1 下 16.51–32.45，远低于 Base 的 59.93。
- **CHART**（2609.22247）：固定 harness 训练出的并行搜索在自身 harness 下 91%，换到不提并行的 harness 只有 2%。
- **Yu et al.**（2609.09134）：在进化后的 harness 下完整模仿强专家，78.0 → 63.1，7 个任务全部下降。原因是规划节奏不再适配 harness。
- **Multi-Harness RL**（2609.04518）：harness 之间的差距（7.13pp）远大于训练增益（+0.48 / +0.77pp）。500 题上 MDE80 约 0.9–1.4pp。

我们的判断：
- "撤除后评测"本身已是标准协议，不是贡献。
- RL 带提示上下文训练（PATS / SkillScaffold / PSP）撤除后基本不掉；SFT 直接在带支架的轨迹上训练（HAT Direct、Yu 模仿、CoTrace SFT）则常常变差。
- LAHE 计划用 SFT，所以"监督如何构造"是真问题。这是 LAHE 的机会，也是风险。

### 2.2 训练期反馈的内容与粒度（对应 LOHI）

- **粒度阶梯已有多种实现**：
  - HarnessAdapt-RL：Skill-Hint（点名文件和修改）/ Skill-Mechanism / Skill-Bank 三档，部署时移除。平均 32.7 / 38.3 / 34.1，机制级最好。
  - Scaf-GRPO：knowledge → planning → solution 逐条累加，取第一档能成功的。
  - SAGE：强度 0–3 逐级尝试。
  - LEAP：5 种特权程度，成功率呈倒 U，π¹ 73.1%，π³ 约 91%，π⁵ 5.22%。原文："more important to be realizable than to provide optimal yet unrealizable corrections."
- **按当前学生错误生成反馈**：
  - PSP：分析器读本组失败 rollout + 参考轨迹，写 3–5 条规则；组成功率 < γ 时触发。
  - HiLL：hinter 读一条错误 rollout + 参考解，与学生共训。
  - HarnessRL：按 blind / saturated / spurious 归因后改 criterion / reference / critique。
  - PATS：按任务类型成功率区间 EXPAND / REVISE / COMPRESS。
- **"自适应"的增益可能不大**：
  - PSP Table 8：64 条冻结指令池轮流抽取得 20.7，在线分析器 21.8，大部分增益来自多样性。
  - SAGE：在线自提示比离线多样化提示高 2.0（单模型、单设置）。
- **"帮得太多"有害**：
  - HarnessRL 的接受带上界拒绝效果过强的指导（例：Δg=+31.7 > 28.0 被拒）。
  - Harness-Zero Table 3：给审查者 oracle 答案，收集成功率 98.6%，SFT 后只有 15%；用参考 harness 审查，收集 59.4%，SFT 后 30%。原文："collection success does not predict distillation value."
  - PATS：静态 55 条技能库能提高即时 SR，但用它热启动训练，最终无支持 SR 70.24，低于空库起步的 80.71。
- **没有人做过**：错误恢复委托（自动恢复 / 学生重试 / 回退）和观察呈现作为训练期干预维度；在多轮轨迹的失败状态处局部介入、回滚重放。

### 2.3 在学生状态上纠错，以及在哪里干预

- **DAgger**（1011.0686）：只在学生访问到的状态上收集专家标签，并且每轮把新旧数据合并训练，误差界从行为克隆的 O(T²ε) 降到 O(uTε_N)。前提有四条：
  - 代理损失强凸，且是 0-1 损失的上界；
  - 可实现性：对任意状态分布，都存在能把损失做到 ε 的策略；
  - 专家能在几步内把学生的错误纠回来（u=O(1)）；
  - 环境和专家固定。

  这些前提在"训练期 harness ≠ H_serve"时不成立。
- **OEC**（2512.14895）：学生先跑到随机步 U(0,30)，专家接管到结束，再做单测过滤和重复行为过滤，学生前缀不算 loss。SWE-bench Verified 上 32B 达到 40.0%，与行为克隆数据混合效果最好。没有做等教师预算对照。
- **Yu et al.**：自动定位失败 turn，专家只重写这一 turn（N=3 候选 + judge 选优），配约 400 条纠错 + 约 50 条能力边界成功样本。结果 78.0 → 79.7（+1.7，与 SEM 同量级）。训练和评测都在同一个 h* 下，没有固定部署 harness 评测。作者把"让 harness 进化感知后续微调"列为 future work。
- **Few Teacher Steps**（2607.04574）：把纠错数据构造写成预算分配问题，按两条成本轴计价：C_i（过滤前生成的全部教师 token）和 C_tr（保留下来训练的教师 token）。同等预算下，在学生状态上加几步不过滤的教师续写（OP-SHORT）最划算。最优续写长度依领域而定。
- **UOPD**（2609.34036）：按教师对学生动作的置信度、取分位数阈值决定在哪一步替换成教师动作，干预率按日程衰减。同干预率下比随机选步高：ALFWorld unseen 88.8 vs 83.8。
- **LEAP**（2410.05434）：教师拿到训练期特权状态，在学生历史上改写 reason 和动作，聚合后 SFT。ALFWorld OOD 65.7 → 91.0（第 1 轮），之后不单调（83.6 → 91.8）。用 Llama3-8B 自己当教师也能到 91.8。理论部分：
  - 可实现性差距 ε；
  - Thm B.6 的性能分解为三项：与特权专家的性能差、H·√(2δ)、DAgger regret；
  - 约束特权专家的拉格朗日解 π ∝ π^E(·|s)·π^E(·|h)^λ（Eq.15–16）。作者因为拿不到 gpt-4o 的 logits 没有实现。

我们的判断：
- "在学生状态上局部纠错"已是成熟路线。LAHE 唯一新的地方是让**学生在分级反馈下自己做对**，代替"教师替学生写"。
- PSP Fig.7 给出了一条反向证据：被反馈决定的那一轮（也就是纠错动作本身），对无提示策略的一阶贡献中位数为 −0.05，迁移几乎全部来自学生本来就会写的轮次。所以"学生自己做对"是否更可学，需要实验回答。

### 2.4 学习效用打分（对应 VALU）

| 方法 | 分数（实际实现） | 参照方向 | 打分对象 | 有无"分数 ↔ 真实收益"验证 |
|---|---|---|---|---|
| NICE | Σ_e η̄_e · cos(E[−∇log f(ŷ)·r], Γ_Adam(z_i))，理论式与 −g_Rᵀg_H 逐项相同 | 验证集 MC 策略梯度（不可微奖励，无 baseline） | 已有训练样本 | 无 |
| LESS | Σ_i η̄_i · cos(∇ℓ(z'), Γ_Adam(z))，LoRA r128 + 投影到 8192 维 | 验证集 NTP loss | 已有样本 | 无；不归一化的内积偏向极短样本，低于随机；不做 warmup 时与随机无差别 |
| GradAlign | cos(g_GRPO(候选), 平均 g_GRPO(验证))，每 10 步重算 | 验证集 GRPO 梯度 | RL 题目 | 无；分数两次独立估计的 Pearson 只有 0.30 / 0.49 / 0.79（k=32/128/512） |
| CROPI | 稀疏随机投影后的离策略 GRPO 梯度余弦 | 多个验证集 | RL 题目 | 离策略与在策略的 top-10% 一致率只有 28.8%；普通投影约 13% |
| Montessori-Instruct | 训一步真实 Adam 后参考集 loss 的下降 | 参考集 SFT loss | **生成器**（用 DPO 训练教师） | 分数本身就是一步真实增益；"优化教师"优于"只挑数据" |
| DITS | (1/ε)[F_val(θ − ηε∇L(z)) − F_val(θ)] + γQ | 验证集不可微指标 | 多智能体生成数据 | Q 值与影响的相关约 0.1，"高 Q、低影响"子集比随机还差 |
| HarnessBandit | α·L̃ + (1−α)·T̃。L = 组内 \|优势\| 均值；T = 当前 harness 梯度 sketch 与其他 harness 梯度 EMA 的余弦 | 其他训练 harness | 6 个固定 harness，事后观测 | 无 L-only / T-only 消融；原始 T 只在约 ±0.03 内波动 |
| SkillScaffold | U_grp = 按成功/失败组加权的 [log p(τ\|x,s) − log p(τ\|x,∅)] 平均 | 同一题 Scout 的成败标签 | 技能卡（事前，正门控弃权） | 有：按效用分五档，实测增益单调上升；随机选择 79.9 vs 完整 94.8 |
| HiLL | R = s(p̂_h;G)·exp(−max(ρ̂_c,0)/T)，ρ = log π(τ\|q+h) − log π(τ\|q) | 同一轨迹的无提示似然 | 提示（hinter 用 GRPO 训练） | 有 p ≥ p_h·exp(−ρ_c) 的界，但只约束训练前策略 |
| PSP（分析用） | ⟨G₀, G_σ⟩ / ‖G_σ‖²，与 VALU 的一阶论证同构（命题 1） | 同一轨迹在无提示视角下的 score | 仅用于解释，不用于选择 | 71% 轨迹为正，中位数 0.24 |
| HarnessRL（经验代理） | Δg = 带候选指导后冻结策略的即时奖励变化，落在 [ε_low, ε_high] 带内才接受 | 无 | rollout 指导、rubric | 消融：去掉 critic 后 64.5 → 59.5 |

我们的判断：
- VALU 的公式和一阶推导都没有理论新意（NICE、PSP 命题 1、HiLL 命题 1 都是同类）。只能作为工程上的选择准则。
- 现有工作都没做"分数 vs 真实一步收益"的样本级相关验证。LAHE 如果在 agent 场景认真做 RQ2，这本身就是可发表的实证结果。
- 已知风险：长度偏置（LESS）、g_R 噪声（GradAlign）、LoRA 初始化与 warmup（LESS）、随机投影不保序（CROPI）、离策略复用不可取（CROPI、NICE）、多样性塌缩（CROPI、DITS）。

### 2.5 模型–harness 交替循环与候选接受规则

| 工作 | 接受/选择规则 | 评测对象 | 关键数字 |
|---|---|---|---|
| Co-Harness（2607.22688） | 结构化归因 + δ_in / δ_out 验收 | 模型+harness 组合 | 交替两轮，三个数学集平均 58.5 → 78.9（Table 6）。SFT 数据与评测题是否分开，文中未说明 |
| WHALE（2609.00196） | 权重更新与 harness 代码搜索小步交替 | 组合；在测试集上挑 checkpoint | 比单独优化一侧高 7.67–24.38pp；单组件基线预算 = 联合方法的累计预算 |
| HarnessAdapt-RL | pass rate 和 trainable rate 都不下降、且至少一个上升（各 184 条 rollout，非显著性检验） | 部署 harness（无 skill）+ 2×2 | 比 GRPO 平均高 9.6 点（44.9 vs 35.3）；rollout 18,056 vs 16,928，教师调用未计入 |
| CoTrace | 冻结的 102 题 promotion split 上，新解决数 > 新破坏数才晋升 | 采用的 harness + 外部 harness | 单次评测噪声 ±2 题；在 evolve 集上赢了搜索的 17 个候选中只有 9 个在 promotion split 上变好；SFT 梯度只占总成本 4% |
| HarnessRL | 在冻结当前策略上实测效果，落在标定带内才接受；下界 = 空变异 95 分位，上界 = 组内极差中位数 | 去掉指导后评测 + OOD | 同算力下 OOD 49.8 vs AMARIS++ 46.9 |
| Yu et al. | minibatch 上提升才保留（GEPA 式） | 同一个 h* | 进化 harness：29.2 → 78.0 |

我们的判断：交替循环、实测接受、配对晋升都已有成熟做法。LAHE 的外环直接借用，不作为贡献。

### 2.6 教学与课程理论（理论来源）

- **L2T**（1805.03643）：把"教"写成 RL 问题。teacher 的状态是学生模型特征加样本特征，动作是逐样本保留或丢弃，奖励是终端奖励 −log(i_τ/T')（学生多快在 dev 集上达标）。一次奖励需要完整训练一次学生，teacher 约 50 次才收敛。LAHE 的 −g_Rᵀg_H 可以看作对这个奖励的单次、事前一阶近似。
- **PAIRED**（2012.02096）：regret = antagonist 回报 − protagonist 回报。不可解的环境里 regret 为 0，所以 adversary 偏好"可解但 protagonist 还不会"的环境。保证依赖 Nash 均衡等强前提。它提示一个风险：只最大化学习信号，可能偏向接近"给完整答案"的干预。
- **ALP-GMM**（1910.07224）：ALP = \|r_new − r_old\|，是事后信号，需要连续参数空间和大量重复采样。不适合用来挑选单个编辑；可以作为失败类别层面的预算分配信号，或作为 VALU 预测的校准标签。

### 2.7 环境与搜索器

- **AppWorld**（2407.18901）：
  - 9 个应用，457 个 API，750 个任务：Train 105 / Dev 60 / Test-N 168 / Test-C 417，每个场景 3 个任务。
  - 评测看数据库最终状态与起始状态的差异；每条测试断言附一句自然语言描述；起始状态可重置（数据库 + 冻结时间）。
  - GPT-4o + ReAct：Test-N TGC 48.8 / SGC 32.1，Test-C 30.2 / 13.0。
  - 论文 v1 没有提到中途 save/load 接口，Simplified ReAct Code Agent 也不在 v1 里，以仓库版本为准。
  - Harness-Zero 说 train+dev 合并后是 147 个任务，与 165 不一致，需核对版本。
  - PSP 用的划分是 90 train / 57 val / 168 test-normal / 417 test-challenge。
- **GEPA**（2507.19457）：
  - 流程：Pareto 选候选 → minibatch（b=3）反思生成新 prompt → minibatch 分数提高才在 D_pareto 上全量评测。
  - Qwen3 8B 上 aggregate 提升 +9.62，24k rollouts 的 GRPO 为 +3.68；6 个任务里只有 AIME 是 GRPO 更好。
  - 评测接口接受 [0,1] 分数加文本反馈，可以接 ΔU。但 Pareto 按实例取最高分、b=3 接受规则会放大噪声，而且 θ 每轮变化后分数矩阵要重建。所以要接 LAHE 必须改搜索逻辑。

## 3. 可直接借用的公式、诊断与工程做法

**打分与诊断公式**
- trainable rate（HarnessAdapt-RL）：去掉截断 rollout 后、所在组仍有成有败的 rollout 数 / 全部采样 rollout 数。
- 开门概率 u(p) = 1 − p^G − (1−p)^G（SAGE 命题 3.2 / HiLL / PATS 附录 C），p=1/2 时最大。是"可训练率"基线的理论版本。
- hint reliance ρ(τ;q,h) = log π(τ|q+h) − log π(τ|q)，迁移加权奖励 R = s(p̂_h;G)·exp(−max(ρ̂_c,0)/T)，T=0.3（HiLL Eq.4–7）。
- 每轮依赖度 d_t = log π(a_t|s_t,σ) − log π(a_t|s_t)；一阶迁移 ηA⟨G₀,G_σ⟩（PSP Eq.9–10）。可以用 d_t 找"决定性轮次"：78% 的轨迹只有 1 个。
- U_grp(s;x)：按成功/失败组加权的平均 token 对数似然比（SkillScaffold Eq.7–8，正门控 U>0 才注入）。
- 可实现性加权：log π(a|h,hint) + λ·log π(a|h)（LEAP Eq.16）。LEAP 自己没实现，我们用开放权重的 Qwen 可以做。
- 依赖度 HGap(π,i,j) = S(π,H_i) − S(π,H_j)，Δ(π) = max_j S − min_j S，要和 S(π,H₁) 一起报告（HAT Eq.3–4）。
- 交互项 I = Δ_M(H_{t+1}) − Δ_M(H_t)，其中 Δ_M(H) = J(θ_{t+1},H) − J(θ_t,H)（CoTrace 2×2）。
- NLL Gap ΔNLL = L_free − L_skill（PATS Eq.19），用作内化程度诊断。
- 初始 KL(π^T_base ‖ π^S_base) 与效用 Δ = score(π^T) − score(π^S)，作为跨视角迁移是否可行的事前预测（π-Distill §7）。

**梯度工程**
- HarnessBandit 的 gradient sketch：只取最后 4 个 block，排除 embedding 和输出头，按各张量 numel 比例做随机坐标子采样，降到 d=65,536；各 rank 求和后再归一化。
- LESS：在 warmup 过的 LoRA（r=128）上算梯度，用 Rademacher 投影到 8192 维；用余弦而不是内积。
- CROPI：投影前先用 precision@k 检查投影是否保序。fp16 全参直接投影基本不保序。
- GradAlign Thm 4.2：二值奖励下，组内标准化保持单题梯度方向；但聚合到多题时，等价于按通过率重新加权各题。

**工程与协议**
- Harness-Zero：h* → 极简 harness 的组件映射表（Table 6）、审查 prompt、隐私字符串过滤、对审查者口吻的 reasoning 做 loss mask。
- HarnessRL：阈值标定（下界 = 空变异 95 分位，上界 = 组内极差中位数）；提案与接受分两次调用；指导字段按季度上限递减。
- CoTrace：harness 指纹（prompt 模板 + 工具绑定 + processor 的哈希）、确定性失败路由表、"已解决且已收进语料才退役"的课程刷新、meta-agent 证据契约。
- Few Teacher Steps：C_i / C_tr 两条成本轴；扫续写长度 K。
- HAT 附录 F：teacher-forced 配对探针（固定参考状态，只变输入提示，测 stop/continue F1 和下一工具准确率），可以低成本诊断"撤掉反馈后动作是否保持"。

## 4. LAHE 必须加入的对照（在 spec §8.1 B0–B10 基础上新增）

| 编号 | 对照 | 来源 | 检验什么 |
|---|---|---|---|
| N1 | PSP（门控 + 分析器，保留指令训练）；SFT 版"PSP-SFT"：对带指令成功的轨迹做拒绝采样，**保留指令**做 SFT | PSP | LOHI 和 F2S 是否胜过同环境的现成方法 |
| N2 | Harness-Zero 式教师 PASS/REPLACE 纠错 SFT，对齐 SFT 样本数、教师调用和 REPLACE 预算 | Harness-Zero | "学生自己做对"是否胜过"教师替学生写" |
| N3 | U_grp 选干预（SkillScaffold） | SkillScaffold | VALU 的反向传播成本是否值得 |
| N4 | ρ / 迁移加权奖励选干预（HiLL） | HiLL | 同上，只需两次前向的对照 |
| N5 | 即时效果接受带（HarnessRL Δg） | HarnessRL | 执行侧经验代理是否已经够用 |
| N6 | u(p̂) ≈ 1/2 校准 / 成功率区间（SAGE、PATS、CHART） | SAGE、PATS | 可学性信号 vs 学习方向信号 |
| N7 | 最小充分粒度规则（从粗到细，取第一档能成功的） | Scaf-GRPO | 粒度选择需不需要学习信号 |
| N8 | 冻结干预池（多样性匹配），对比在线生成 | PSP Table 8 | "按当前学生自适应"本身的增益 |
| N9 | F2S 三臂：带反馈直接训练 / HAT 式删提示保留标签 / F2S（含合法性过滤），监督 token 对齐 | HAT、PSP D.4 | F2S 是否必要、是否有害 |
| N10 | OP-SHORT：学生前缀 + 少量不过滤教师续写，扫 K | Few Teacher Steps | 最便宜的纠错数据基线 |
| N11 | UOPD 式按教师不确定度选干预步 | UOPD | "在哪干预"的选择 |
| N12 | Montessori 式"一步真实 LoRA 训练 + 参考评估"、DITS 式"一步更新 + H_serve rollout 差分" | Montessori、DITS | 作为 RQ2 的一步真值 oracle，也作为同预算的竞争评分器 |
| N13 | GEPA 直接优化 H_serve、不训练；以及 GEPA + LAHE 叠加 | GEPA | 审稿人必问："为什么不直接优化部署 prompt" |
| N14 | HarnessBandit 选择器，以及把 T 的参照换成 g_R 的变体 | HarnessBandit | 拆出"参照方向"这一项的贡献 |
| N15 | harness-matched SFT 与 mixed-pool SFT | CoTrace | 排除"只是数据格式与 H_serve 一致" |
| N16 | LEAP：特权教师在学生历史上改写 reason 和动作，聚合后 SFT；含"学生自己带特权当教师"的版本 | LEAP | 不经环境验证的教师改写 vs 学生在提示下自产、经环境验证的动作 |

## 5. 评测与统计协议借鉴

- **checkpoint 选择**：在验证集上选，不能在测试集上选（PSP 的做法）。HiLL、SAGE、OPSD、Scaf-GRPO、WHALE 都在测试基准上挑 checkpoint，LAHE 不能照做。
- **训练种子**：多数工作每个配置只训练 1 次，HarnessAdapt-RL 和 CoTrace 都承认这一点。"同一 checkpoint 评 3 次"不等于 3 个训练种子。LAHE 正式结论至少要 3 个训练种子。
- **功效**：
  - Multi-Harness RL 在 500 题上 MDE80 约 0.9–1.4pp，同配置重跑约 6% 题目结果翻转；
  - CoTrace 单次评测噪声 ±2/102 题；
  - AppWorld Test-N 只有 56 个场景，一个场景约 1.79pp。

  所以 Phase 1 要先估噪声，再定样本量。
- **报告格式**：HAT 的 checkpoint × 部署 harness 全矩阵（加 HGap、Δ、Worst 列）；HarnessAdapt-RL 的 2×2 配对 bootstrap；CoTrace 的交互项 I。
- **预算记账**：
  - rollout、教师 token、GPU-h 分项记账（HarnessAdapt-RL Table 13、CoTrace Table 5）；
  - 教师成本用 C_i（含被拒绝、被剔除的部分）和 C_tr 两条轴；
  - 学生重试、环境步数和梯度计算单独列一项，否则提示级干预几乎不花教师 token，会占便宜；
  - WHALE 的做法：单组件基线的预算 = 联合方法的累计预算。
- **泄漏诊断**：
  - Multi-Harness RL 的"由优势预测 harness 身份"：Cross 归一化下超额准确率 +4.48pp。同一失败状态的不同干预如果进同一比较组，会编码干预身份。
  - π-Distill 的关键词泄漏检测和"评测期泄漏率"。

## 6. 对 spec 的勘误与待核实项

| spec 位置 | 原文 | 核实结果 |
|---|---|---|
| §11.2 第 4 条 | "PAIRED: Unsupervised Environment Design by Regret (NeurIPS 2020)" | 正式标题是 *Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design*（NeurIPS 2020，arXiv 2012.02096） |
| §11.2 第 5 条 | "ALP-GMM: Automatic Curriculum Learning for Deep RL (CoRL 2020)" | ALP-GMM 原论文是 *Teacher Algorithms for Curriculum Learning of Deep RL in Continuously Parameterized Environments*（CoRL 2019，PMLR v100，arXiv 1910.07224）。"Automatic Curriculum Learning for Deep RL" 是同组的另一篇综述 |
| §11.2 第 2 条 | Lauffer et al., ICML 2026（PMLR v306） | arXiv 2512.14895 与 OpenReview 页面存在；会议卷号未核实 |
| §5.4 / §6.1 | AppWorld `save_state()/load_state()` 可用于配对重放 | AppWorld 论文 v1 只保证起始状态可重置，中途状态的 save/load 是否覆盖数据库、IPython 变量、消息历史要到仓库核实。最稳的方案是重置后重放已记录的前缀代码 |
| §6.1 | train/dev 数量"下载后统计" | 论文：Train 105 / Dev 60（共 55 个场景，每场景 3 题）。Harness-Zero 写的是 147，PSP 用的是 90/57，版本口径需核对 |
| §6.3 | Simplified ReAct Code Agent 作为 H_serve | 不在 AppWorld 论文 v1 中（v1 只有 ReAct / PlanExec / FullCodeRefl / IPFunCall），以仓库版本为准并锁定 SHA |
| §6.4 | "初期不用修改 GEPA 本身的搜索逻辑" | 不成立：Pareto 按实例取最高分、b=3 minibatch 接受、分数矩阵可复用，这三点都与 ΔU 噪声大、θ 每轮变化冲突（g7 笔记） |
| §4.2 / §5.3 | `EDIT_FEEDBACK` 含"完整答案"档 | AppWorld 的 gold 解用了内部数据，这一档基本不可能转成 H_serve 合法监督；Harness-Zero 的 oracle 对照显示它还会诱导捷径。建议只作对照或上界 |

## 7. 逐篇速查卡

重合度指与 LAHE 的重合（高 / 中 / 低）。"BL" 表示应作为 baseline 或评测协议来源。详细内容见对应笔记。

| 简称 | 一句话 | 与 LAHE 重合 | BL | 笔记 |
|---|---|---|---|---|
| Yu et al. | harness 进化后完整模仿强专家掉 14.9 点；改为只重写学生失败 turn +1.7；作者把"感知后续微调的 harness 进化"列为 future work | F2S 中高，LOHI 中 | 是 | g1 |
| HarnessAdapt-RL | 机制级 skill + tool/hook 进化，pass 与 trainable rate 双不降才接受；在固定 H0 下增益不显著（+0.7） | LOHI 粒度高，接受规则高，2×2 中高 | 是（B4 + Skill-Mechanism） | g1 |
| HarnessRL | JIT critic 在冻结策略上实测候选，按标定带接受（上界拒绝"帮太多"）；rubric RL，单轮 | 接受机制高，VALU 低中 | 评分器对照 | g1 |
| CoTrace | 只用与采用 harness 指纹一致的成功轨迹做 SFT；外部 harness 下 checkpoint 增益消失 | H_serve 中高 | 是（数据配方） | g1 |
| Co-Harness | 交替修 harness 与 SFT，数学 58.5 → 78.9；无撤除评测 | 外环 | 可选 | g2 |
| WHALE | 小步交替优于一次跑满；预算对齐协议扎实；不评测迁移 | 外环 | 是（同预算） | g2 |
| Harness-Zero | AppWorld 上审查 agent PASS/REPLACE → 极简 harness 合法监督 → SFT → 撤除支架，SGC 26.8 → 58.9；"收集成功率不能预测蒸馏价值" | F2S 高，H_serve 高 | **最强 BL** | g2 |
| AppWorld | 750 任务，457 API，数据库状态 diff 评测，起始状态可重置 | 环境 | — | g2 |
| HAT | 控制职责内化：Layered 监督 + cue dropout + 退火课程；Direct SFT 在弱 harness 下崩溃 | H_serve 高，F2S 中 | 是（F2S 三臂） | g3 |
| HarnessBandit | 用 \|优势\| 与梯度 sketch 余弦选训练 harness；余弦只有约 ±0.03 | VALU 中高（机制） | 是（选择器） | g3 |
| PATS | 按任务成功率区间改训练期 scaffold，部署撤除；"推理有用 ≠ 训练有用" | LOHI 中，动机高 | 是（可学性选择） | g3 |
| SkillScaffold | 无额外 rollout 的似然比效用 U_grp 选技能、正门控弃权；分档验证单调 | VALU 高（角色） | **VALU 首要对照** | g3 |
| CHART | 按行为频率带轮换 harness；提前切换有害 | 外环低 | 并入 N6 | g3 |
| Multi-Harness RL | 多 harness RL 增益低于检测阈值；MDE80 与"优势泄漏 harness 身份"诊断 | 评测协议 | 协议 | g3 |
| HiLL | hinter 读学生错误生成提示，按 hint reliance 加权的迁移奖励训练 | LOHI 高，VALU 中高 | 是（N4） | g4 |
| PSP | AppWorld + Qwen3-4B：读失败写逐任务指令，保留指令做 GRPO；跨视角训练崩溃；冻结池接近在线 | LOHI 高，F2S **冲突** | **必须** | g4 |
| π-Distill | 同一参数的特权教师 / 学生联合训练；低初始 KL 且 Δ>0 时跨视角迁移有效 | F2S 中高 | 建议 | g4 |
| OPSD | 自蒸馏到"看过参考解的自己"；单轮数学有效，多轮 agent 上（PSP 复现）低于 base | 低（反证） | 可选 | g4 |
| Scaf-GRPO | 离线三层提示，取最小充分层；他人复现时未超过 GRPO | LOHI 粒度高 | 是（N7） | g4 |
| SAGE | 策略自生成提示，目标是让组内结果混合（p≈1/2）；理论只管信号数量 | LOHI 中 | 是（N6） | g4 |

| DAgger | 在学生状态上收集专家标签并聚合数据，误差界从 T²ε 降到 uTε；有强前提 | 理论 | — | g5 |
| LEAP | 特权教师在学生历史上改写动作；特权程度呈倒 U；可实现性理论界（Thm B.6） | F2S 理论高，LOHI 中 | 可选 | g5 |
| OEC | 学生前缀 + 专家接管 + 过滤；SWE 32B 40.0% | 纠错数据 | 是 | g5 |
| Few Teacher Steps | 纠错数据 = 预算分配问题；OP-SHORT 最划算 | 预算协议高 | 是（N10） | g5 |
| UOPD | 按教师不确定度选干预步，比随机选步高 5 点 | "在哪干预"高 | 是（N11） | g5 |
| NICE | 验证集策略梯度 × 训练样本 Adam 更新方向的余弦，与 VALU 公式相同 | VALU 公式高 | 是（实现参考） | g6 |
| LESS | LoRA 梯度 + 投影 + 余弦；内积的长度偏置、warmup 的必要性 | VALU 工程 | 实现参考 | g6 |
| GradAlign | RL 选题用 GRPO 梯度余弦；分数可重复性低 | VALU 中 | 噪声参照 | g6 |
| CROPI | 离策略影响 + 稀疏投影；保序性差 | VALU 中 | 反例参照 | g6 |
| Montessori-Instruct | 一步真实训练的影响 → DPO 训练数据生成器；优化生成器优于只挑数据 | "学习效用驱动生成器"高 | 是（N12） | g6 |
| DITS | 多智能体生成数据的影响估计；执行价值与学习价值相关约 0.1 | 动机高 | 是（N12） | g6 |
| L2T | teacher 以学生学习速度为奖励 | 理论 | — | g7 |
| PAIRED | regret 驱动的可解且有挑战的环境设计 | 理论 | 低成本 regret 代理 | g7 |
| ALP-GMM | 绝对学习进度作为课程信号 | 理论 | 校准标签 | g7 |
| GEPA | 反思 + Pareto 的 prompt 进化；等预算下优于 GRPO | 搜索器；动机威胁 | 是（N13） | g7 |

