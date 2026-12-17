# g5 精读笔记：学生状态上的专家纠错 / 在哪里干预

范围：DAgger（1011.0686）、OEC（2512.14895）、Few Teacher Steps（2607.04574）、UOPD（2609.34036）。
本组重点核查四件事：纠错数据怎么构造（切换点、续写长度、过滤）；有没有做等教师预算对照；covariate shift 的理论结论和前提；在哪一步干预的选择规则。

---

## [1011.0686] A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning（DAgger）
- 基本信息：AISTATS 2011 / CMU（Ross, Gordon, Bagnell）/ 文中没有给代码，只有 YouTube 演示视频链接。
- 问题与动机：序列决策里学习者的动作会改变后续输入，违反 i.i.d. 假设。只在专家状态分布上训练的行为克隆（BC）误差随 T 平方增长。已有方法（Forward Training、SMILe、SEARN）要么训练非平稳策略，要么得到随机混合策略，而且迭代次数多。
- 方法：
  1. 迭代 i：执行混合策略 π_i = β_i π* + (1−β_i) π̂_i，采样 T 步轨迹；对**所有访问到的状态**向专家要标签 D_i = {(s, π*(s))}；**聚合** D ← D ∪ D_i；在全量 D 上训练 π̂_{i+1}；最后在验证集上选最好的 π̂_i（Alg. 3.1）。
  2. 等价于 Follow-The-Leader：第 i 轮的在线损失是 ℓ_i(π) = E_{s∼d_{π_i}}[ℓ(s,π)]。任何 no-regret 在线算法都能替换 FTL（§4）。
  3. β_i 只需满足平均值趋于 0；最简单的无参版本是 β_i = I(i=1)，作者说实践中常常最好（§3）。
  4. 关键引理（Lemma 4.1）：||d_{π_i} − d_{π̂_i}||_1 ≤ 2Tβ_i，即每步以概率 β_i 换成专家执行，所造成的状态分布偏移最多随 Tβ_i 线性增长。
- 理论结论（本组核查重点）：
  - BC（Thm 2.1）：若 E_{s∼d_{π*}}[ℓ(s,π)] = ε，则 J(π) ≤ J(π*) + T²ε，而且这个界是紧的（Kääriäinen 2006 给出 Θ(T²ε) 的例子）。
  - 一般化（Thm 2.2）：若 π 在**自己诱导的分布**上损失为 ε，并且专家在任意一步偏离后的 cost-to-go 增量 ≤ u，则 J(π) ≤ J(π*) + uTε。
  - DAgger（Thm 3.1/3.2）：N = Õ(T)（或 Õ(uT)）轮后，存在 π̂ ∈ π̂_{1:N}，使 E_{d_π̂}[ℓ] ≤ ε_N + O(1/T)，且 J(π̂) ≤ J(π*) + uTε_N + O(1)。
  - 有限样本（Thm 3.3/3.4/4.2）：额外加 ℓ_max·sqrt(2log(1/δ)/(mN))，需要 N = O(T² log(1/δ))（Thm 3.4 是 O(u²T² log(1/δ))），m = O(1)。
  - **O(εT) 成立的前提**：(a) 代理损失 ℓ 是 0-1 损失的上界，且强凸、有界，这样 FTL 才是 no-regret；(b) 误差归约假设：对任意输入分布，Π 中都有策略能达到 ε，这是可实现性类假设；(c) u = O(1)，即专家能在几步内从学习者的错误中恢复。作者指出最坏情况 u = O(T)，这时 DAgger 和 BC 一样是二次的；(d) 环境动力学和专家都固定，专家在任意访问状态上都可以查询；(e) 数据要跨轮聚合（FTL），不能只用最新一轮。
  - 另外，两个界里的 ε 不是同一个量：BC 的 ε 是在专家分布上测的，DAgger 的 ε_N 是在学习者诱导状态的聚合分布上、最优策略事后的损失，后者可能更难做小。所以"T² 对 T"不是同等 ε 下的对比。
- 实验设置：Super Tux Kart（人类专家，线性岭回归控制器，每轮约 1000 个数据点，20 轮）；Super Mario Bros.（能读取游戏内部状态的近最优规划器作专家，4 个线性 SVM，每轮 5000 个数据点，20 轮）；手写 OCR（约 6600 词，线性 SVM，贪心解码）。基线：Supervised(BC)、SMILe、SEARN。横轴用"训练数据量"，等于按专家标注数对齐。
- 关键结果：Kart 上 DAgger 15 轮后不再掉出赛道，SMILe 20 轮后每圈仍约掉 2 次，BC 不随数据增加而改善（Fig. 2）。Mario 上 β_i = 0.5^{i−1} 时 3030，β_i = I(i=1) 时 2980，都优于 SEARN/SMILe/BC（Fig. 4，§5.2）。OCR：无结构 82%，BC 83.6%，DAgger 85.5%，SEARN α=1 接近 DAgger（Fig. 5）。
- 局限：作者承认需要 no-regret 或强凸代理损失，这个假设比 SEARN 等只需分类器的归约更强（§4.2）。我看到的问题：实验只用线性学习器；没有专家标注成本模型，每个访问状态都要标注；u 和误差归约假设在实践中无法检验。

- 与 LAHE 的关系：
  - 覆盖组件：LOHI（在学生访问状态上获取监督）的理论祖先；协同进化循环（每轮重新 roll-in、重新诊断）。重合度：思想层面高，机制层面低。DAgger 不改 Harness，不改反馈粒度，也没有学习价值打分。
  - **对"可变 Harness"场景能说明什么**：
    1. 要在 H_serve 下得到 O(uTε) 型保证，训练数据的状态分布必须来自 H_serve 下学生自己诱导的分布。训练期 Harness 一旦改变观察呈现或错误恢复方式，就等价于换了 MDP，Thm 3.1/3.2 只对训练期 MDP 成立，不能直接迁移到 H_serve。
    2. Lemma 4.1 给了一个可用的类比：如果训练期 Harness 只在比例 β 的步上与 H_serve 不同，例如只在失败点插入提示，那么状态分布偏移 ≤ 2Tβ。所以干预强度应像 β_i 那样逐轮退火、平均值趋于 0，否则训练分布和部署分布的差距会一直存在。
    3. 误差归约假设要求标签能被 H_serve 下可见信息"实现"。如果监督标签依赖训练期提示中的隐藏信息，学生在 H_serve 下无论如何学不到，ε_N 下不去。这正好为 F2S 剔除"依赖隐藏信息的样本"提供了理论理由，可以在论文里这样引用。
    4. DAgger 的保证依赖跨轮数据聚合（FTL）。LAHE 每轮只做"一次正常 SFT"，如果只用当轮数据，就失去了 no-regret 解释。
  - **不能说明什么**：DAgger 的标签是专家动作，而 LAHE（LOHI 的提示级别）的标签是学生在提示下自己生成、再经环境验证的动作，不保证等于 π*，不满足 DAgger 的损失定义。DAgger 只回答"在哪些状态上要标签"，不回答"给什么形式的反馈学习价值更高"，也不涉及 Harness 编辑的选择（VALU 的问题）。它也没有成本模型，不能用于预算对照。
  - 差异空间：反馈粒度和恢复委托作为可选干预；标签由学生自产再转换；按学习价值挑选干预。
  - 可借用：Lemma 4.1 风格的分布偏移界，用来论证训练期 Harness 干预比例的退火；数据聚合；β_i = I(i=1) 作为最简设置；以"训练数据量 / 专家标注数"为横轴的对比方式。
  - 是否作 baseline：作为概念 baseline，LLM 上的实现就是 Few Teacher Steps 的 OP-Short K=1（教师只给下一步）。不需要单独复现原版。
- 原文关键句："any such no regret algorithm, combined with additional reduction assumptions, must find a policy with good performance under the distribution of observations it induces"（Abstract）；"In the worst case, u could be O(T) and the forward algorithm wouldn't provide any improvement over the traditional supervised learning approach"（§2.2）。

---

## [2512.14895] Imitation Learning for Multi-turn LM Agents via On-Policy Expert Corrections（OEC）
- 基本信息：2025-12-16 / UC Berkeley、Cornell、Scale AI（工作在 Scale AI 完成）/ 代码 github.com/niklaslauffer/on-policy-expert-corrections。Few Teacher Steps 引用时注明它将发表于 ICML 2026。
- 问题与动机：用专家轨迹 SFT 多轮 LM agent 会遇到 covariate shift，偏移既来自环境状态，也来自 agent 自己的历史 token（思考和工具调用）。作者把 DAgger 的思想改造成可以配合拒绝采样的数据生成方式。
- 方法（纠错数据构造）：
  1. **切换点**：rollout 前抽 switch ∼ U(0,30)；学生先跑到第 switch 步，然后换成专家（Alg. 1，§4.1）。如果学生在切换前已经提交，整条丢弃。这样诱导的是 pooled-turn 分布，Few Teacher Steps §B.2 给了证明。
  2. **续写长度**：专家一直跑到结束或超时，没有上限。
  3. **格式重写**：切换时把历史改写成专家的脚手架格式，包括 system prompt、问题描述和工具调用格式。训练时再改回学生格式。专家不知道前面是另一个模型生成的（§3.1）。
  4. **过滤**：只保留通过全部单元测试的轨迹；重复过滤，规则是同一动作（含参数）连续 3 次，或读文件命令连续 20 次以上（§3.3）。
  5. **on-policy masking**：学生前缀部分不计 loss，只训练专家段（§3.2）。
- 实验设置：SWE-agent 脚手架，SWE-smith 实例。7B：Student-7B 是 Qwen2.5-Coder-7B-Instruct 在 5000 条 Claude-3.7 轨迹上 SFT 得到，专家是 SWE-agent-LM-32B，用 4121 个实例跑 3 遍，每个模型额外混入 1000 条原始 Claude 轨迹。32B：Student-32B 在 2000 条 Claude 轨迹上训练，专家是 Claude-3.7-Sonnet，用 2308 个未训练过的实例。基线：BC（专家从头跑）和全 on-policy（学生从头跑），三者都加拒绝采样和重复过滤。方法是 RFT 式 SFT，3 epoch，lr 5e-5（App. C）。
- 关键结果：
  - SOTA：OEC-SWE-32B 在 Verified 上 40.0%、Lite 上 33%；OEC-SWE-7B 在 Verified 上 20.8%、Lite 上 17%（Table 1）。相对 BC 分别 +13% 和 +14%（相对值，摘要）。
  - 32B：961 OEC + 961 BC 比纯 2000 BC 多解 23 个 Verified 实例（4.6%）。最好的是 961 OEC + 2000 BC，40.0%；+3000 BC 是 36.0%（Table 3，§4.2）。**OEC 和 BC 混合最好**（Fig. 3）。
  - 全 on-policy（已过滤到成功轨迹）在 7B 上几乎无提升，在 32B 上"severely decreased"（§4.2）。
  - 消融（Table 2）：7B 无 masking 17%（无影响），无过滤 11%（对比 17%）；32B 无 masking 31.8%（对比 40%，几乎抵消全部收益），无过滤 36.4%。过滤掉的比例：7B 8.46%（读文件 167 条 + 相同动作 93 条），32B 3.63%。
  - **切换时机**：把 1200 条 OEC 按切换点分成 0–6、7–15、16–30 三段，每段 372 条 + 372 条 BC，Verified 分别为 31%、32.4%、32.6%（§4.2）。作者结论是"越晚切换越好"，但差距只有 1.6 个点，单次运行，没有置信区间，我认为证据弱。
  - 偏移度量：用 Qwen3-8B embedding 对每轮历史求 Fréchet Distance。10 个实例 × 50 条 rollout。FD 先降到约第 10 轮，然后急升到第 30 轮，之后持续上升（Fig. 4/5/6）。
- 局限：作者承认 OEC 没有 DAgger 的 no-regret 保证；只做了一轮，微调后学生前缀会越来越 off-policy；需要专家来源（§5 Limitations）。我看到的问题：横轴是"样本条数"，不是教师 token，**没有做等教师预算对照**。OEC 每条的专家段比 BC 短，按条数对齐时 OEC 用的专家 token 可能更少，但文中没有给数字。切换前就结束而被丢弃的学生 rollout 成本也没有统计。最后一个 OEC 数据点来自更难的实例分布（12% 解决率），作者自己用虚线标注。
- 与 LAHE 的关系：
  - 覆盖组件：LOHI 的"完整答案 / 专家接管"粒度；F2S 转换的格式部分。重合度：中。
  - 差异空间：OEC 只有一种干预（专家接管到结束），切换点随机，标签是专家动作。LAHE 的提示级别（约束类别 / 机制提示）让学生自己产生正确动作，并在失败点而不是随机点干预。
  - **可借用 / 警示**：(1) 全 on-policy 成功轨迹 SFT 在 32B 上会掉点，而 LAHE 的提示级别样本本质上是学生自产的成功动作，必须做同类检查（重复过滤，以及和 BC 数据混合）。(2) 拒绝采样不够，必须加行为层过滤（§3.3），这是 F2S 的必要步骤。(3) 学生前缀 masking：LAHE 的 F2S 样本应只对修正后的动作计 loss。(4) 切换时历史格式重写，本身就是一个轻量的"Harness 转换"，可作为 F2S 的工程参考。
  - 是否作 baseline：应作为 baseline。实现方法：在 AppWorld 上用同一教师，学生 roll-in 到 U(0, T_max) 的随机步，教师接管到结束，加成功过滤、重复过滤和前缀 mask，并与 BC 1:1 混合。
- 原文关键句："OEC trajectories do not enjoy the same theoretical no-regret learning benefits of the traditional DAgger algorithm since the underlying state distribution is still not completely on-policy."（§3.1）；"a small proportion of low-quality, positive trajectories can greatly destabilize learning"（§5）。

---

## [2607.04574] A Few Teacher Steps Go a Long Way: Cost-Efficient On-Policy Data Augmentation for Agent Post-Training（Few Teacher Steps，本组核心）
- 基本信息：arXiv v2 2026-08-29 / Stanford、NYU / ICML 2026 Workshop RLxF / 文中未找到代码链接。
- 问题与动机：一旦决定在学生状态上向教师要监督，真正的问题就变成**有限监督预算怎么分配**：多做完整示范、加长续写、做结果过滤，还是覆盖更多学生诱导的上下文。"一条训练样本"不是可比的成本单位，而且"随机采样一个学生状态"在变长 rollout 下定义不清。
- 方法（预算分配框架）：
  1. **两条成本轴**（§2.3）：C_i 是过滤前生成的全部教师推理 token，被丢弃的也算；C_tr 是保留下来、每个 epoch 实际训练的教师 token。两者都可以按 token 或教师 turn 计。作者不给两者加权，而是分别画两张图。|Q_train| 当作超参数单独控制，不当第三条预算轴，因为扩大任务池需要昂贵的人工标注。
  2. **配方 G = (ρ, π_e, n, Ψ, T_switch, K, Φ)**（Eq. 11）：ρ 是生成前缀的策略，π_e 是教师，n 是每个任务的提议数，Ψ 是前缀过滤器，T_switch 是切换时刻采样器，K 是教师续写的 turn 上限，Φ 是续写后过滤器。Alg. 1 在构造数据时同时累计 C_i 和 C_tr。
  3. **上下文分布**（Eq. 7/8）：d^{ρ;w}_μ 由权重 w_t(τ) 决定。w=1 是 pooled-turn，长轨迹贡献更多质量；w=1/T 是 trajectory-uniform，每条轨迹等权。两者只在 T 固定时一致。先跑完再取 t′∼Unif{1..T(τ)} 得到 trajectory-uniform（本文做法）；先抽 t′∼Unif{1..T_max}、超出就拒绝，得到 pooled-turn（OEC 做法，App. B.2 Eq. 23–24 有证明）。加上 Ψ、Φ 后的分布由 Eq. 25 给出。
  4. **SFT 目标**：L_SFT(θ; d) = E_{h∼d}[KL(π_e(·|h) || π_θ(·|h))]，即前向 KL，等价于交叉熵 E[−log π_θ(a*|h)]（Eq. 9/10）。多轮续写按自回归因子分解（Eq. 22）。**K>1 时，后面几轮监督的是"教师后代上下文"，不是学生诱导的上下文**。这就是 K 控制的"广度–深度"权衡（App. B.1）。
  5. **一轮协议 BC+OP**：π_1 = SFT(π_0, D_BC)，用 π_1 roll-out 生成 D_OP，再**从 π_0 重新初始化**，在 D_BC ∪ D_OP 上训练（Eq. 14）。
  6. 四种配方（Table 1）：PURE-BC（靠 n 扩量）；**OP-SHORT**（不过滤，K 很小）；OP-SUCCESS（K=T_max，Φ=续写成功）；OP-CRITICAL（再加 Ψ=1{r(τ)=0}，只在学生失败的任务上问教师）。Table 1 也列出了 OEC 和 LEAP 的配方以便定位，但 LEAP 没有实际复现；OP-SUCCESS 被说成"类似 OEC 的拒绝采样设置"。
- 实验设置：HotpotQA（Search-R1 设置，T_max=5，学生 Qwen2.5-3B-Instruct，教师 Qwen3-235B-A22B，|Q_train|=1000，每题 n=3 次 rollout，全参 SFT，在 dev 上选 lr 和 checkpoint，在 7.4k 条困难测试题上报告）；ALFWorld（学生 Qwen3-0.6B，教师经 RL 的 Qwen3-8B，|Q_train| ∈ {64,128,256}，K ∈ {1,5,∞}）；Terminal-Bench-Dev（学生 Qwen3-8B，教师 GLM-4.6，D_BC 是 OpenThoughts-Agent-v1-SFT 的 15,209 条，70 题 × 3 次）。

- 关键结果：
  - HotpotQA（Fig. 2）：在两条成本轴上，OP 配方都高于继续加 n 的 PURE-BC，后者收益递减。OP-SHORT 的 K 从 1 到 3 递增，**K=5 反而变差**，尽管花的 token 更多（§3.1）。过滤配方（OP-SUCCESS/CRITICAL）在 C_tr 轴上看起来好，但在 C_i 轴上不占优，因为被拒的教师 token 照样计费。整体量级：测试 pass@1 的纵轴范围只有 36.5–39.0，各配方差距大约 1–2 个点。dev 上的 95% CI 宽约 ±1.8（Fig. 6），很多配方的 CI 重叠。
  - ALFWorld（Fig. 3）：三种 |Q_train| 下 OP-SHORT 都高于 pure BC。最好的是 K=5，并且优于 K=∞。过滤配方在 C_i 轴上没有带来与成本相称的收益。在 64 个任务时，OP-CRITICAL 的样本全被过滤掉。混合比例（Fig. 4）：在 147K/296K/562K 三档教师监督 token 预算下，最优 on-policy 比例约为 90%/50%/90%。纯 BC（r=0）和纯 OP（r=1）都不是最优。
  - TB-dev（Fig. 5，§3.3）：只用 10% D_BC 时，pure BC 11.4%；OP-SHORT K=3 为 16.0%（329+329）和 19.0%（720+720），**超过 OpenThoughts-Agent 用全量 15,209 条 SFT 加 720 个 GRPO 任务得到的 17.3%**。但 Table 5 的数字和 Fig. 5 不完全一致：pure BC 10% 是 11.9%；OP-SHORT 2% K=3 是 16.1%，2% K=∞ 是 **18.0%**（Fig. 5 标的是 16.3%），5% K=3 是 19.1%；pure OP K=∞ 16.7%，高于 K=3 的 14.7%。也就是说，**在 TB-dev 上长续写不差，甚至更好**。作者在 F.1 承认"最优续写长度应随任务 horizon 设置"。
- 局限：作者承认只做了一轮增强，三个可验证 benchmark，完整对比只在 HotpotQA/ALFWorld 上做；对长 horizon、无自动验证、迭代采集的情形结论可能改变；没有预测最优 K 的理论（§4）。我看到的问题：(1) 学生 rollout 的推理成本和环境调用成本都不计入预算，只算教师 token；(2) D.1 写"Each iteration fine-tunes the latest checkpoint"，与正文"从 π_0 重新初始化"矛盾；(3) Fig. 6 给 OP-SUCCESS/CRITICAL 也标了 K=1/2/3/5，与 Table 1 中 K=T_max 的定义不一致，含义不明；(4) HotpotQA 的效应量小，没有做多种子训练；(5) "few steps" 这个标题级结论在 TB-dev 上没有得到支持。
- 与 LAHE 的关系：
  - 覆盖组件：**预算公平对照**（高重合，直接提供了框架）；LOHI 的"完整答案"粒度，相当于 OP-SHORT K=1，以及在失败状态上干预（OP-CRITICAL 的 Ψ）。重合度：作为 baseline 和评测协议是高；作为创新威胁是中，因为它不改反馈粒度、不改 Harness、不做学习价值打分。
  - 差异空间：本文所有 OP 标签都是教师动作。LAHE 的提示级别让学生自产正确动作，教师 token 很少，但需要"学生重试 + 环境验证"，这部分成本本文完全不计。本文的 Ψ/T_switch 是固定规则（均匀或只看失败任务），LAHE 用 VALU 按学习价值挑选干预。本文只做一轮，LAHE 是多轮、g_R 每轮重算。
  - **对 LAHE"同教师预算"对照的直接要求**：
    1. 至少报告两条轴：C_i（所有提示生成、Meta-Agent/GEPA 提案、教师续写的 token，**包括被验证拒绝、被 F2S 剔除、被 VALU 淘汰的部分**）和 C_tr（保留并训练的监督 token）。但 LAHE 的提示级样本训练的是学生 token，不是教师 token，所以 C_tr 要改成"监督 token 总数"，并单列"其中教师生成的比例"。
    2. 必须加第三条成本轴：学生重试和环境步数，以及 VALU 的梯度计算（g_R 的 REINFORCE 估计、每个候选的 g_H）。否则 LAHE 会在"教师 token"轴上占不公平的便宜。
    3. 控制 |Q_train| 相同；对比对象从同一个 BC 暖启动的 π_1 出发，最终从 π_0 重训，或者明确用续训，两边一致即可。
    4. baseline 集合：PURE-BC（加 n）、OP-SHORT K∈{1,3,5}、OP-SUCCESS、OP-CRITICAL，以及 BC:OP 混合比例的扫描。如果 LAHE 在 C_i 轴上赢不了 OP-SHORT，"可变 Harness"的价值就站不住。
  - 可借用：G 元组可以直接扩展为 LAHE 的配方描述，加上反馈粒度 g、恢复委托 r、观察呈现 o 三个维度；Alg. 1 的成本累计方式；pooled-turn 与 trajectory-uniform 的区分（LAHE 只在失败点干预，会诱导一个按失败重新加权的分布，需要像 Eq. 25 那样写出来）；"先 BC 暖启动，再在学生状态上补数据"的协议。
  - 是否作 baseline：**必须**。OP-SHORT 是 LAHE 最强的低成本 baseline。AppWorld 上的实现：π_1 roll-out，t′∼Unif{1..T(τ)}，教师续写 K 轮，不过滤；扫 K；在两条成本轴上画曲线。
- 原文关键句："filtering is most useful when the SFT training compute is scarce, not when teacher inference is the binding resource."（§3.1）；"increasing K trades broader coverage of sampled contexts for deeper teacher recovery from each sampled context."（App. B.1）。

---

## [2609.34036] UOPD: Uncertainty-Aware Intervention for On-Policy Distillation of Multi-Turn Agents（UOPD）
- 基本信息：2026-09-26 / UC Irvine、U. Michigan / 代码 github.com/onepounchman/UOPD（基于 Trinity-RFT）。
- 问题与动机：标准 OPD 对学生的差动作只能降低其概率，不能阻止它被执行，导致错误在多轮中累积，也降低了后续监督的质量。作者要回答的是**什么时候让教师替换学生动作**。
- 方法：
  1. **干预规则（在哪一步干预）**：每一轮学生先提出 a^S_t，教师算不确定度 δ_t。主信号是教师置信度，即教师对学生动作的长度归一化负对数似然 δ^conf = −log π_T(a^S|h)/|a^S|；备选信号是学生–教师置信度差 δ^gap（App. D.4）。若 δ_t > τ_n，就从教师采样 a^T_t 并执行；否则执行学生动作。
  2. **自适应阈值**：τ_n = Quantile_{1−r_n}(D_n)，D_n 是最近不确定度分数的缓冲区，每个 episode 开始时重算，episode 内固定。目标干预率按线性日程衰减 r_n = r_start + (r_end − r_start)·min(n/N_decay, 1)（Eq. 2）。默认 3B 学生 30%→5%，1.5B 学生 50%→30%（Table 4）。作者的说法是"率决定干预多少，不确定度决定在哪干预"。
  3. **损失**：未干预轮用 OPD 反向 KL（token 级优势 log π_T − log π_S,old，PPO 裁剪）；干预轮用 −β log π_θ(a^T|h)，即对教师动作做 SFT，期望梯度等于前向 KL（Eq. 3/4）。β=1。
  4. **理论**：Thm 1 是有限 horizon 的性能差分恒等式，J(π_G) − J(π_S) = E_{π_G}[Σ_t I_t (Q^{π_S}(h,a^T) − Q^{π_S}(h,a^S))]。在 Assumption 1（平均可恢复性：被选中的轮上教师动作平均优势 ≥ γ）下，J(π_G) − J(π_S) ≥ γ E[N_int] ≥ 0。Prop 1 给出一个一步、三动作的构造：同样步长下，反向 KL 更新让回报下降，教师动作 SFT 让回报上升（App. A.2）。
- 实验设置：ALFWorld（3553 个训练游戏，140 seen / 134 unseen，50 步上限）、WebShop（128 条测试指令，15 步上限）、Search（Search-R1 设置，4 个多跳数据集共 22,523 题，8 轮上限）。学生 Qwen2.5-3B/1.5B-Instruct（Search 用 1.5B base），教师是 GiGPO 训练的 Qwen2.5-7B / SearchR1-7B。**教师和学生必须共用 tokenizer**，因为教师要给学生 token 打分。基线：OPD、TCOD-F2B/B2F、FTB-OPD（在高分歧步做纠正，并用配对学生续写验证）。ALFWorld 训练 250 步，WebShop 150 步，Search 300 步。
- 关键结果：
  - 动机实验（§3，App. C，Table 3）：100 个 valid-seen 任务，取第一个置信度低于 25 分位（τ_C ≈ −1.216）的轮，而不是置信度最低的那一轮。最终 93 个匹配任务。只替换一步：成功率 学生 13.98%（13/93），随机一步 16.13%（15/93），低置信一步 **25.81%（24/93）**；有回访状态的轨迹比例 93.55% / 91.40% / 80.65%。随机和低置信两种干预用的教师步数相同。
  - 主结果（Table 1）：3B 学生：ALFWorld seen 90.0 vs OPD 88.1，unseen 88.8 vs 85.3；WebShop score 82.4 vs 77.5。1.5B 学生：WebShop score 76.8 vs 66.3，SR 58.6 vs 52.3，平均轮数 7.9→6.8。Search 1.5B 在 4 个数据集上提升 2.67–8.00 个点，平均轮数 5.19→3.90（Fig. 3）。
  - 消融（Table 2，3B）：**同样干预率日程下随机选轮**：unseen 83.8（对比 88.8），WebShop 77.3（对比 82.4）。β=0（只执行不学）：unseen 80.8，比默认低 8.0 个点。不执行教师动作：WebShop 77.6。日程：恒定 15% 的 unseen 是 89.6，为最高；50%→30% 在 WebShop 上只有 69.9。**更高的干预率不一定更好**。
  - 训练时间：比 OPD 多 11.5%（ALFWorld）和 14.7%（WebShop）开销，比 FTB-OPD 少 13.8% 和 36.5%（Fig. 5）。
  - 干预动态（App. F）：最后 20 个 batch 里按 episode 平均的实际干预率约 2%，按轮数加权约 4%；只有约 22% 的轨迹被干预过；干预位置没有持续前移。
- 局限：正文没有单独的 Limitations 节。结论里提到未来要做更长 horizon，并按难度和学生进度自适应预算。我看到的问题：(1) Thm 1 是恒等式加一个近乎假设结论的条件（Assumption 1 直接假设被选轮上教师优势为正），而且它只说明**辅助 rollout 策略 π_G** 的回报更高，没有说明训练后的学生更好；(2) Prop 1 是单步玩具构造；(3) 动机实验只有 93 个任务，24 对 15 的成功数差，没有显著性检验；(4) 与 OPD 和其他基线比较时没有对齐教师生成 token 数，只报告了训练时间；随机消融对齐的是干预率，这是本组唯一的"同教师步数"严格对照；(5) 需要白盒教师 logprob，黑盒 API 教师不可用；(6) ALFWorld/WebShop 只把最近 2 步放进 prompt，这本身就是一种 Harness 设置，对结论的影响没有讨论。
- 与 LAHE 的关系：
  - 覆盖组件：LOHI 的"在哪一步干预"（高重合，给出了可操作的选择规则和随机对照）；"完整答案"粒度加错误恢复（教师动作被执行后，学生从新状态继续，类似 LAHE 的"自动恢复"委托）。VALU：低，UOPD 按教师不确定度选轮，不按学习价值。
  - 差异空间：UOPD 的干预只有一种，即教师动作替换；LAHE 可以在同一状态上选反馈粒度（类别 / 机制 / 答案）和恢复方式。UOPD 的选轮信号是"教师觉得这一步不像自己"，不等于"这一步的数据对 H_serve 下的 Verifier 奖励梯度有用"；LAHE 的 VALU 正好可以与它对比。UOPD 是在线 RL 式 OPD，LAHE 是离线 SFT 循环，训练范式不同。
  - 可借用：(1) **"等干预率的随机选轮"消融**，LAHE 必须照做：同样数量的干预，随机状态对比失败状态对比 VALU 选择；(2) 分位数阈值加衰减日程，作为干预预算控制器，也呼应 DAgger 的 β 退火；(3) δ^conf 可作为 VALU 的廉价代理或预筛；(4) Prop 1 提醒我们 F2S 样本用哪种损失方向会影响更新方向。
  - 是否作 baseline：在"在哪干预"这个维度上应作为 baseline，但要改成 SFT 版本，以符合 LAHE 的离线 SFT 设定：用 π_1 roll-out，按教师 NLL 的分位数选轮，在选中的轮上让教师给出动作并执行，学生继续；收集后 SFT。前提是教师与 Qwen3-4B 共用 tokenizer，比如用更大的 Qwen3 教师。
- 原文关键句："The target rate controls how much the teacher intervenes, while uncertainty determines where it intervenes."（§4.2）；"The two intervention conditions use the same amount of teacher assistance, yet selecting a low-confidence step produces a larger gain."（§3）。

---

## 本组小结

### 四项核查对照表
| | DAgger | OEC | Few Teacher Steps | UOPD |
|---|---|---|---|---|
| 切换点 / 干预点 | 每个访问状态都标注；执行用 β_i 混合 | 先抽 switch∼U(0,30)，提前结束就丢弃（pooled-turn） | t′∼Unif{1..T(τ)}，trajectory-uniform；OP-CRITICAL 只在失败任务上 | 每轮按教师 NLL 与分位数阈值比较；干预率按日程衰减 |
| 续写长度 | 1 步，只要标签 | 到结束 | K 为可调参数；HotpotQA 最优 3，ALFWorld 最优 5，TB-dev 上 K=∞ 不差 | 1 步替换，然后交回学生 |
| 过滤 | 无 | 单测全过 + 重复过滤 + 学生前缀 mask | OP-SHORT 不过滤；SUCCESS/CRITICAL 作为对照 | 无过滤；β 加权 SFT |
| 等教师预算对照 | 横轴为训练数据量（≈ 专家标注数） | **没有**，按样本条数对齐 | **有**，C_i 和 C_tr 双轴，控制 |Q_train| | 只有"等干预率随机"消融；与其他基线未对齐 token |
| 理论 | O(uTε_N) 对比 BC 的 T²ε；前提见上 | 无（自认无 no-regret 保证） | 无最优 K 理论，只有上下文分布的形式化 | 性能差分恒等式 + 可恢复性假设；单步 KL 方向反例 |

### 对 LAHE 创新性的威胁（按严重程度排序）
1. **Few Teacher Steps（OP-SHORT）**：在学生诱导状态上放几步不过滤的教师续写，在匹配预算下就能稳定超过 BC，也不输给过滤版本。LAHE 的"完整答案"粒度加"失败状态干预"本质上就是 OP-SHORT/OP-CRITICAL。LAHE 剩下的空间只有：提示级反馈让学生自产动作、按学习价值选干预、多轮迭代。这三点都必须在 C_i 轴上赢过 OP-SHORT 才成立。
2. **UOPD**：已经给出"在哪一步干预"的可操作规则，以及等干预率的随机对照，收益明显（unseen +5.0）。如果 LAHE 只说"在学生失败状态上干预"，没有比教师不确定度选轮更好的证据，"在哪干预"这一点不构成新意。
3. **OEC**：学生 roll-in 加专家接管、mask 和过滤这套配方已经成型，并有 SWE-bench SOTA。它对 LAHE 主要是 baseline 和经验警示，新意威胁中等偏低。
4. **DAgger**：理论祖先，新意威胁低，但它设定了门槛：LAHE 要说明为什么"学生在提示下自产 + 转换"的标签比直接要专家标签更好。
- 本组四篇都**没有**：改变反馈粒度或观察呈现、Feedback-to-Supervision 转换（OEC 的格式重写只是表层）、用奖励梯度估计干预的学习价值、固定 H_serve 下的迁移评测。这些仍是 LAHE 的差异空间。最接近"提示让学生自己做对"的是 Few Teacher Steps 引用的 LEAP（Choudhury & Sodhi 2025，特权 AI 反馈）和 privileged self-distillation（Zhao 2026b），不在本组，建议补读。

### LAHE 最值得借用的
- Few Teacher Steps 的 G 元组和双成本轴，直接作为 LAHE 预算对照的协议。在此基础上加"学生重试 / 环境步 / VALU 梯度计算"作为第三轴。
- UOPD 的等干预率随机选轮消融，以及分位数阈值加衰减日程，作为干预预算控制器。
- OEC 的重复过滤规则、前缀 mask、与 BC 数据混合；Few Teacher Steps 的"BC 暖启动后再补 OP"，以及混合比例扫描（最优约 50–90%）。
- DAgger 的 Lemma 4.1，用来论证训练期 Harness 干预比例应退火；跨轮数据聚合。

### 发现的 LAHE 方法或理论缺陷
1. **标签不是专家标签**：LOHI 提示级样本是学生自产动作，经环境验证。这类似"已过滤的 on-policy 成功轨迹"，而 OEC 发现这类数据在 32B 上会明显掉点（§4.2），重复行为还会被放大（§3.3）。F2S 需要加入行为层过滤和 BC 混合，并做"只用学生自产成功样本"的消融。
2. **一轮一次 SFT 且不聚合数据，会失去 DAgger 式的 no-regret 解释**。建议 D 跨轮累积，或说明为什么不需要。
3. **训练期 Harness ≠ H_serve 本身就是分布偏移源**：DAgger 的保证只在训练所用的 MDP 下成立。干预比例如果不退火，训练和部署之间的状态分布差距约为 2Tβ（Lemma 4.1 类比），这会直接削弱 Δ_transfer。
4. **VALU 是固定状态分布的一阶量**：U(H) = −g_Rᵀ g_H 只衡量当前 θ 下一步 SGD 的局部收益，看不到"训练后学生访问新状态"这种 on-policy 纠错的主要收益来源（covariate shift 被修复）。这是 VALU 和本组核心机制之间的理论缺口。至少要在实验中检验 VALU 排序与多步训练后 Δ_transfer 的秩相关。
5. **预算口径风险**：提示级干预的教师 token 很少。如果只按教师 token 对照，LAHE 会占便宜；Few Teacher Steps 也没有统计学生和环境成本，LAHE 不能照搬它的单一口径。
6. **效应量预期**：Few Teacher Steps 在 HotpotQA 上各配方差距只有 1–2 个点，CI 重叠。LAHE 在 AppWorld + 4B LoRA 上的差距可能同样小，需要事先规划多种子训练和足够大的测试集。

---

## 补充：[2410.05434] LEAP
（全称：Better than Your Teacher: LLM Agents that Learn from Privileged AI Feedback）
- 基本信息：arXiv v1 2024-10-07 / Cornell、ASAPP Research（Choudhury & Sodhi，共同一作）/ 代码 https://leap-llm.github.io（摘要）。
- 问题与动机：DAgger 式交互模仿要求专家能从学生到达的任意状态给出纠正，这在 POMDP 里比完成原任务更难（§1、§3.1）。作者的做法是给教师一份只在训练期可得的特权状态，把教师面对的问题变成全可观 MDP。核心难点是"特权信息用得越多，纠正越准，但学生在没有特权信息时越学不会"，作者称之为 realizability 权衡。
- 方法：
  1. **特权状态是什么**（§3.1，App. C.2–C.4）：ALFWorld 是任务、必需物体、关键位置、最优动作序列；WebShop 是目标属性、价格约束、需要选的 option、一个满足全部条件的示例商品；InterCode 是 ground-truth Bash 命令（附录 prompt 写的是"最优 SQL 命令 + 期望观察"，与正文的 Bash 不一致，像是 prompt 复制错误）。
  2. **教师给的是纠正动作，不是反馈**：教师 π^E(ρ̃_t, ã_t | ρ_t, a_t, h_t, s_t) 直接输出改写后的 reason 和 action（Eq. 3）。一次调用处理整条失败轨迹，按 JSON 逐步给出 corrected_reason / corrected_action；WebShop 和 InterCode 的 prompt 要求"稀疏纠正"，用 is_corrected 标记（App. D.2.1、D.3.1）。prompt 规定"假设学生在 t 之前一直沿原轨迹走"，所以纠正动作**不执行、不经环境验证**。只对失败 rollout 调教师（§3.2，App. C.2）。
  3. **训练标签构造**：样本是 (h_t, ρ̃_t, ã_t)，h_t 是学生自己 rollout 的历史，只含部署时可得信息；标签由带特权的教师生成。新数据与历史数据**聚合**后 SFT（Alg. 1 第 7–8 行，按 DAgger/FTRL 解释为 no-regret），或者用 DPO/KTO 以 (ρ̃,ã) ≻ (ρ,a) 相对 π_{i−1} 更新（解释为 OMD）。π_0 是在 demo 上 BC 得到的，demo 的 reason 由 gpt-4o 按"只用当前及之前观察"自动补写（App. D.1.3）。
  4. **"只用部署时可得信息"是怎么保证的**：**只靠 prompt 指令**："不要在 reason 中包含特权状态的任何信息""给出一般原则或提示""不要直接指示学生去目标位置"（App. D.1.1）。文中没有任何自动检测泄漏或按可实现性过滤样本的步骤。需要注意的是，约束只针对 reason 文本；ã 本身仍是看过特权状态后选出的（Fig. 5b 中 π³_E 的动作就是直接去 stoveburner 4），然后配上一个"常识化"的理由。
- **Realizability 的理论分析**（§3.3，App. B）：
  - 定义平均可实现性差距 ε(π^E,T) = sup_π (1/T) Σ_t E_{(s_t,h_t)∼d^π_t} ||π^E(a|s_t) − π*(a|h_t)||_1（Def. 3.1/B.2），恢复系数 H(π^E) = max_{s,a} |A^{π^E}(s,a)|（Def. B.3）。
  - Thm 3.2/B.4：N 轮后存在 π 使 (1/T)J(π) ≥ (1/T)J(π^E) − H(π^E)(ε(π^E,T) + γ(N))，γ(N) 是 DAgger 的平均 regret。证明是性能差分引理 + Hölder + DAgger 保证，沿用 Swamy et al. 2022。
  - 约束特权专家（Def. B.5）：π^E_δ = argmin KL(π̃(·|s,h) || π^E(·|s)) s.t. KL(π̃(·|s,h) || π^E(·|h)) ≤ δ，也就是在非特权专家 π^E(·|h) 的 δ-KL 球内尽量靠近特权专家。由 Pinsker 得 ε(π^E_δ) ≤ √(2δ)（Eq. 12）。Thm B.6：(1/T)J(π) ≥ (1/T)J(π^E) − [(1/T)(J(π^E) − J(π^E_δ)) + H(π^E_δ)(√(2δ) + γ(N))]。δ→0 时可实现性项变小，但与特权专家的性能差和 H 变大，存在最优 δ。
  - 实用近似（App. B.2）：拉格朗日解为 π ∝ π^E(ρ,a|s) · π^E(ρ,a|h)^λ（Eq. 15）。可以从带特权和不带特权的教师各采 N 个回答，按 log π^E(·|ρ,a,h,s) + λ log π^E(·|ρ,a,h) 重加权再采样（Eq. 16）。**作者没有实现这个方法**，因为 gpt-4o 拿不到 logits，实验里只用 prompt 近似。
  - 我看到的问题：(a) 假设 Π 包含所有基于历史的策略，所以模型容量带来的差距不在界里；(b) Eq. 12 用 π^E(·|h) 替换 π*，需要 π* 恰好是 TV 距离最小者，而 Def. B.2 中的 π* 定义为"最优策略"，两者不一定一致；(c) ε 和 δ 在实验中都没有测量，理论与实验之间只有定性对应；(d) 界依赖数据聚合，DPO 版本不聚合，靠 OMD 解释。
- 实验设置：ALFWorld（3257 个训练游戏，30 步，测试 134/136 OOD 和 139/140 ID，正文与表注数字不一致）；WebShop（12086 个训练任务，500 个测试，30 步）；InterCode Bash（NL2Bash 4 个子集中前 2 个训练、后 2 个测试，10 步）。学生 Llama3-8B，InterCode 另有 70B，均为 LoRA r=128、1 epoch（InterCode 5 epoch）、lr 3e-5（Table 4）。教师 gpt-4o，temperature 0.3。基线：ReAct + gpt-4o/claude-3.5/gemini 等（**均不带特权信息**）、BUTLER、WebShop IL。没有报告教师 token 数、纠正样本数或带特权教师自身的成功率（未在文中找到）。
- 关键结果（多轮迭代）：
  - ALFWorld OOD（Table 1 上）：π_0 65.7 → π_1 **91.0** → π_2 83.6 → π_3 91.8；动作数 18.6 → 11.3。ID（Table 1 下）：68.6 → 96.4 → 90.0 → 94.2。ReAct gpt-4o 为 65.7（OOD）/ 54.3（ID）。**第 1 轮贡献几乎全部收益，之后不单调**，π_2 的回退来自 HEAT/LOOK 类（§4.2）。正文说"4 iterations"，表里只有 π_0–π_3。
  - WebShop（Fig. 3，§4.3）：score 29.4 → 51.8 → **61.8**（π_2）；gpt-4o 为 58.4。正文同一段还写了"best policy (π_2) achieving 61.4"，与 61.8 矛盾。OPT 分量 42.4 对比 gpt-4o 的 22.1。
  - InterCode（Table 2）：8B 41.4 → 49.9（低于 gpt-4o 71.3）；70B 60.3 → 71.8。表中只有 π_0/π_1，正文却说跑了 2 轮。作者承认教师本身很强时学生难以超越（§4.4）。
  - **特权程度消融**（Fig. 5，§4.5，ALFWorld，只跑 1 轮）：用 5 种 prompt 措辞控制特权信息使用量（π¹_E 到 π⁵_E）。成功率 π¹_E 73.1%、π³_E 约 91%、π⁵_E 5.22%，呈倒 U 型。π⁵_E 远差于 π¹_E，说明"可实现"比"正确"更重要。
  - **自我改进**（Fig. 6，§4.6）：Llama3-8B 同时当学生和带特权的教师，65.7 → 82.1 → 91.8，与 gpt-4o 教师的最好结果持平。作者的解释是 ALFWorld 上"特权状态承担了主要作用"。
  - SFT vs 偏好（Table 3，ALFWorld，1 轮）：ID 上 SFT 96.4、KTO 87.1、DPO 74.3（β=0.1/0.01 都是 74.3）；OOD 上 91.0 / 88.1 / 71.6。
  - **是否在无特权信息条件下评测**：是。测试时学生 prompt（App. D.1.2、D.2.2）只有任务、历史、当前观察和候选动作，不含特权状态（§3、Fig. 1 图注）。"超过教师"比较的是学生与**不带特权的** gpt-4o ReAct。
- 局限：作者承认 rollout 耗时高、教师纠正输出很长（§6）。我看到的问题：(1) 所有结果都是单次运行，没有种子和 CI，迭代曲线也不单调；最好策略在验证集上挑选，但验证集规模没有说明。(2) 纠正动作不经环境验证。(3) 防泄漏只靠 prompt，没有量化泄漏率。(4) 特权程度的 5 档只是措辞差异，不是可度量的 δ。(5) 附录多处复制错误：InterCode 教师 prompt 写成 SQL/"shopping task"，D.3.2 学生模板与教师模板相同，C.3 小标题写成 "ALFworld"。(6) 没有任何教师预算口径。

- 与 LAHE 的关系：
  - 覆盖组件：**F2S 转换（高重合）**。LEAP 的 realizability 正是 LAHE "转换成 H_serve 下合法可得信息的监督"所要求的条件，而且 LEAP 已经给出理论（Thm B.4/B.6）和倒 U 型实证。**LOHI 的反馈粒度（中）**：π¹_E 到 π⁵_E 是教师侧"用多少特权信息"的扫描，与 LAHE 的"无提示 / 约束类别 / 机制提示 / 完整答案"是同一条轴的另一种参数化。**H_serve 迁移评测（中）**：LEAP 的部署 prompt 固定，训练期唯一的变化是教师可见特权状态，这正是"训练期 Harness ≠ H_serve、在固定 H_serve 下评测"的一个特例。**协同进化循环（中）**：多轮 roll-in、纠正、聚合、SFT，但 Harness 不变。**自我改进版**（学生自己带特权当老师）与 LAHE"学生在提示下自产正确动作"在概念上高度接近。VALU 和预算对照：低。
  - LAHE 相对它的差异空间：
    1. **标签来源**：LEAP 的标签由教师离线改写，不执行；LAHE 让学生在提示下自己生成动作并由环境验证。学生自产动作天然更接近学生分布，可实现性更高，这一点需要用实验证明，而不是直接宣称。
    2. **合法性判定**：LEAP 只用 prompt 约束 reason 文本；LAHE 的 F2S 如果能给出**可计算的合法性判据**（例如看动作在无提示条件下能否被预测），就是实质差异。
    3. **干预选择**：LEAP 的特权程度是手工选的一档全局设置；LAHE 用 VALU 按状态、按轮选择粒度。
    4. **Harness 维度**：LEAP 不改观察呈现，也不改错误恢复方式。
  - **对 LAHE F2S 的直接警示**：LAHE 当前写法是"剔除依赖隐藏信息的样本"，这相当于 δ→0 的极端。LEAP 的 Fig. 5 显示 π¹_E（几乎不用特权）只有 73.1%，明显低于折中档的 91%。**二值剔除很可能过于保守**，F2S 应改成带阈值或连续加权的形式，并扫描阈值。另外，合法性要分开定义 reason 合法和 action 合法。LEAP 的做法是"动作由特权决定、理由写成常识"，这可能让学生学到在部署分布上不成立的伪相关，即作者在 §5 提到的 latching/spurious correlation 风险。ALFWorld 上之所以成立，是因为物体位置先验确实可以从环境统计中学到。
  - 可借用：
    1. Thm B.6 的分解（与特权专家的性能差 + H·√(2δ) + regret），可作为 F2S 的理论依据直接引用。
    2. **Eq. 16 的重加权可以在 LAHE 中真正实现**，因为 Qwen3-4B 是开放权重。可以定义可实现性分数 r(a) = log π_θ(a|h) − log π_θ(a|h, hint)，或用 log π(a|h,hint) + λ log π(a|h) 加权 F2S 样本。这正好补上 LEAP 自己没做的部分。
    3. 特权程度扫描的实验设计：LAHE 应做"提示泄漏程度 × 成功率"的倒 U 检验。
    4. is_corrected 稀疏纠正的输出格式，以及 reason 自动补写模板。
    5. 自我改进设定，可作为"无强教师"消融。
  - 是否作 baseline：**应作为 baseline**，包括两个版本。AppWorld 实现：特权状态取 AppWorld 自带的 ground-truth 解答代码或 API 调用序列，以及相关数据库状态。用 π_1 roll-out，对失败轨迹调用 LEAP 教师 prompt（π³_E 档措辞，稀疏纠正），得到 (h_t, ρ̃_t, ã_t)，聚合后 SFT，跑 2–3 轮，测试时用 H_serve、不带特权。版本一用同一强教师；版本二用 Qwen3-4B 自身带特权当教师。对照时按 Few Teacher Steps 的口径记录教师 token。
- 原文关键句："A crucial requirement for the privileged expert teacher is that it must not reveal privileged information in its feedback to the learner."（§3.1）；"π5 is much worse than π1, showing that it's more important to be realizable than to provide optimal yet unrealizable corrections."（§4.5）。
