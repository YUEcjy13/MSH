# g4 精读笔记：训练期提示 / 特权信息 → 无提示策略

对应 LAHE 的 LOHI（反馈粒度干预）与 Feedback-to-Supervision（F2S）转换。共 6 篇，按威胁程度排序见文末"本组小结"。
四个核查点在每篇中用【自适应】【价值定义】【无提示评测】【多轮问题】标出。

---

## [2604.00698] Learning to Hint for Reinforcement Learning（HiLL）
- 基本信息：2026-04-01 / UCSD + Snowflake AI Research / 代码 https://github.com/Andree-9/HiLL
- 问题与动机：GRPO 在全错组上优势为零。已有提示方法的提示是固定的（离线生成、部分解答），并且只按"能否把全错组变成混合组"评价提示。作者指出，提示让带提示输入产生了信号，不等于能改进测试时的无提示策略。
- 方法：
  1. 【自适应】是。只对全错组 I 干预。hinter H_φ 的输入是题目 q、从当前全错组中随机取的一条错误 rollout τ_k、参考解 z⋆：{h_j}_{j=1..M} ~ H_φ(·|q, τ_k, z⋆)（Eq.3）。hinter 本身用 GRPO 在线训练，所以提示同时随学生错误和 hinter 参数变化。
  2. 无效提示（格式错、泄露最终答案或关键中间计算、超长）给 R_fail = −0.2。泄露的具体判定方法未在文中找到。
  3. 【价值定义】hint reliance：ρ(τ;q,h) = log π_θ(τ|q+h) − log π_θ(τ|q)（Eq.4）；ρ_c(q,h) 为带提示的正确轨迹集合 C 上 ρ 的均值（Eq.5）。
  4. 命题 1（Transfer bound，附录 A 证明）：ρ_c = log(p_h/p) + KL(P_h(·|r=1) ‖ P(·|r=1))，因 KL≥0 得 p ≥ p_h·exp(−ρ_c)。实际估计量按长度归一：ρ̂_c = (1/|C|) Σ ρ(τ)/|τ|（Eq.6），需两次 teacher-forcing 前向。
  5. 迁移加权奖励（Eq.7）：R(q,h) = s(p̂_h;G) · exp(−max(ρ̂_c,0)/T)，其中 s(p;G) = 1 − p^G − (1−p)^G（信号产生项，p=1/2 最大），后一项为信号迁移项（ρ≤0 时取 1）。T = 0.3。
  6. 选 h⋆ = argmax R；若 R>0，用 (q+h⋆, 新 rollouts) 替换原组。reasoner 的采样和 log-prob 都条件在 q+h⋆ 上（保持提示在上下文，on-policy，Eq.8）；M 个候选提示组成 hinter 的 GRPO 组（Eq.9）。
- 实验设置：reasoner 为 Llama-3.2-3B-Instruct、Qwen2.5-7B-Instruct；hinter 由 Qwen3-4B-Instruct 初始化。数据为 OpenR1-Math 15k（同 SAGE）。两策略都用 GRPO（DAPO 设置，无 KL），500 步，batch 128，G=8，lr 1e-6，M=4，8×B200。评测 Average@16；每 50 步评一次，报告 Average@16 最好的 checkpoint。基线数值直接取自 SAGE 论文。
- 关键结果（Table 1）：
  - Llama ID 均分：HiLL 24.6，SAGE 23.9，HiLL w/o TW 23.7，GRPO 21.9；OOD（GPQA/MMLU-Pro）35.3 / 34.0 / 34.5 / 33.1。
  - Qwen2.5-7B ID：44.2 / 42.3 / 42.7 / 41.1；OOD：51.0 / 48.6 / 49.2 / 47.4。
  - Fig.2：去掉迁移权重后 hint reliance 随训练持续上升，HiLL 保持低位。Fig.3：T ∈ {0.2, 0.3, 0.4} 都优于 w/o TW。
  - Fig.4 / Table 2：HiLL 的提示更短、数学表达式更少。例：18 词、带提示通过率 0.13，对比 w/o TW 的 108 词、通过率 0.38，即低通过率但"更可迁移"的提示被选中。
  - 开销（§5.2）：Llama 每步耗时约为 GRPO 的 3.8×，Qwen 约 2.6×（SAGE 为 2.3×）。
- 【无提示评测】是，"The hinter is never used at evaluation"（§5.1）。
- 局限：作者承认有延迟开销。我看到的问题：
  1. 命题 1 只约束**当前、更新前**策略的无提示成功率 p，没有说明在 τ 上训练一步后 p 会升多少，所以它不是训练迁移保证。
  2. 只干预全错组时 p 本来很小，ρ_c ≥ log(p_h/p) 必然偏大。
  3. 长度归一化后的 ρ̂_c 已不满足命题 1 的等式。
  4. checkpoint 在测试基准上选；基线数字照搬；未报告种子数。
- 与 LAHE 的关系：
  - 覆盖：LOHI（按学生当前错误生成反馈，高）；VALU（"按对无提示策略的迁移价值给干预打分"，中高，用的是似然比而非奖励梯度）；协同进化（hinter 与 reasoner 共训，中）；无提示评测（高）；F2S（无，HiLL 把提示留在上下文里训练）。
  - LAHE 剩余空间：(a) VALU 用独立 H_serve 参考任务上的 g_R 与转换后数据梯度做内积，ρ 只看同一条轨迹在两种上下文下的似然差，两者可以直接对比；(b) 多轮 agent、在失败状态处局部干预、回滚重放；(c) 提示之外的干预类型（错误恢复委托、观察呈现）；(d) 固定预算 SFT，不是 RL。
  - 可借用：ρ 和 s(p;G)·exp(−ρ/T) 作为 VALU 的低成本对照评分；"去掉桥接语 'Here is a hint' 可降低 reliance"（附录 B）这一工程细节；hinter 的提示模板。
  - 作为 baseline：应作为。实现时不训练 hinter，由 GEPA/Meta-Agent 提出候选反馈，在转换前的成功轨迹上算 ρ̂_c，用 Eq.7 选干预，与 VALU 选择在同等计算下比较。
- 原文关键句："a hint that creates learning signal under the hinted input does not necessarily improve the no-hint policy used at test time"（Abstract）；"creating signal is not enough: the signal should also transfer back to the original question"（§1）。

## [2609.29051] From Self-Distillation to Self-Practice: Privileged Information for Multi-Turn Agents（PSP）
- 基本信息：v2 2026-10-15 / Texas A&M + AWS AI (Amazon) / 项目页 https://sux1ngyu.github.io/PSP/。文中给出 verl 上的参考实现片段（附录 C.2），未见代码仓库链接。
- 问题与动机：【多轮问题】作者在多轮 agent 上发现，on-policy self-distillation（OPSD，把学生拉向"带特权信息的同一模型"的 token 分布）会让学生学到教师的形式，而学不到只有特权信息 σ 才能决定的内容。图 1 中，训练后的学生不带 σ 时，复现了"两轮、自信收尾"的结构，但调错了 API，在什么都没算时就宣布完成，提交了一个从未赋值的变量。每个断言都是会被执行的动作，错误会跨轮累积，最差会低于未训练的 base。根因是 Yang et al. 2026a 给出的不可约差距 I(Y_k; σ | X, Y_<k) > 0（§3）。这一行为在从未写过指令的验证任务上同样出现，说明它是被训练出来的，不是被提示出来的（D.3）。
- 方法：
  1. 【自适应】是，而且是样本级、动态的：σ_x = W(x, F_x, r_x)（Eq.6）。分析器 W（冻结的 Qwen3.6-27B）读取当前组的学生 rollouts F_x（AppWorld 最多 6 条），以及一条参考轨迹 r_x（W 训练前对每个任务自采 16 条，AppWorld 90 个训练任务中 81 个至少有 1 条成功），输出 3–5 条正向祈使规则。每次触发都重新生成。
  2. 门控 g(x) = 1[p̂_x < γ]（Eq.7）。触发时丢弃无提示组，用 σ_x ⊕ x（作为 `<skills>` system 消息）重采 n 条，并**把 σ 保留在训练上下文中**。目标函数为 J = E[(1−g) L_x({τ}) + g L_{σ⊕x}({τ⁺})]（Eq.8），即原样 GRPO，不存在跨视角项（Remark 2）。
  3. 【价值定义】PSP 没有给提示打分的奖励，只有门控。它对"为什么能迁移"给了分析：
     - 每轮依赖度 d_t = log π(a_t|s_t,σ) − log π(a_t|s_t)（Eq.9）。
     - 命题 1：沿特权视角走一步 θ' = θ + ηA·G_σ 后，log π_θ'(τ|x) − log π_θ(τ|x) = ηA⟨G_0, G_σ⟩ + O(η²)（Eq.10），其中 G_0、G_σ 分别是同一轨迹在两种视角下的 score。
  4. 实测（Fig.3、Fig.7，n=107 条成功特权轨迹）：
     - 78% 的轨迹只有 1 个"决定性轮次"（占总 |d_t| ≥ 20%），没有一条超过 3 个。
     - |d_t| < 0.1 nats/token 的轮次，两视角梯度余弦中位数为 0.53；决定性轮次降到 0.09。
     - ⟨G_0,G_σ⟩/‖G_σ‖² 在 71% 的轨迹上为正，中位数 0.24。非决定性轮次贡献 +0.32，决定性轮次贡献 −0.05。即迁移来自 σ **没有**决定的那些轮次。
- 实验设置：AppWorld（90 train / 57 val / 168 test-normal / 417 test-challenge）和 SWE-bench Verified（在 SkyRL-v0 293 个任务上训练）。学生为 Qwen3-4B、Qwen3-8B、Gemma4-E4B，非思考模式。GRPO n=8，500 步，每步 32 个任务，lr 1e-6，8×H200。基线有 GRPO、OPSD、GRPO+OPSD、Skill-SD、RLSD、SDAR、OPID，所有方法使用同一 σ、同一分析器和参考池。每 5 步在**验证集**上评测选 checkpoint，再用 5 个新种子测 test。
- 关键结果：
  - Qwen3-4B 八项均分（Table 1）：PSP 16.7，RLSD 12.1，GRPO 10.6，base 4.4，OPSD 3.4。test-normal TGC：21.8 / 18.3 / 13.2 / 5.4 / 3.9。
  - 8B（Table 2）：27.4 vs GRPO 25.6，OPSD 5.3 低于 base 12.3。Gemma（Table 3）：32.5 vs 27.2，OPSD 0.6。SWE-bench 平均（Table 4）：10.57 vs GRPO 8.35、RLSD 10.43。
  - 对 GRPO 的相对提升为 7%–58%。D.3：OPSD 的 actor 熵在第 12 步从 0.009 升到 1.27。
- 关键消融：
  - "always"（每题都加σ、rollouts 翻倍）：4B 14.6，8B 20.1（低于 GRPO 25.6）。
  - 冻结指令（Table 8，4B test-normal/challenge TGC）：每任务 1 条为 14.0 / 6.3；8 条池为 19.6 / 8.3；64 条池为 20.7 / 8.9；在线 PSP 为 21.8 / 9.4。
  - 去掉参考 r_x（Table 5）：4B 从 16.7 降到 10.5。
  - 采样对照（D.1）：4B 在 82 个全失败任务上，128 条无提示采样救回 12 个，8 条带指令采样救回 21 个。
  - 同等 27B 预算下与 SFT 对比（Table 9，分析器换成 4B 自身）：SFT 14.8，PSP γ=0.3 为 17.6，γ=0.1 为 14.8。从 SFT 初始化（Table 10）时，PSP 17.3–19.1，GRPO 17.7，在噪声范围内持平。
  - 门控比例从 0.86 降到 0.42，学生自身通过率从 0.06 升到 0.50（Fig.8）。
- 【无提示评测】是，验证和测试都不带特权指令（C.2）。
- 【多轮问题，跨视角训练】D.4：在完全相同的 PI 引导 rollouts 上，用 importance sampling 修正后去训练**无提示视角**，两种视角的通过率都崩溃；训练特权视角时两者都上升（带指令通过率从 0.16 升到 0.42）。原因是特权轨迹包含无提示视角不会产生的动作，权重 e^{−d_t} 能压住该轮，但后续状态都是经由该动作到达的。
- 局限：作者承认分析器未换更大模型，且信用加权方法可与 PSP 结合。我看到的问题：每个方法只训练 1 次，std 只反映评测种子；AppWorld 分析器提示要求写具体 API 名和参数形状，σ 带有任务级程序性信息，且无后过滤；参考文献中没有 π-Distill、HiLL、SAGE、Scaf-GRPO，而 PSP 的"训练特权视角 + 共享参数迁移"基本就是 π-Distill α=1 加在线分析器和门控。
- 与 LAHE 的关系：
  - 覆盖：LOHI 的反馈内容维度（高：同环境 AppWorld、同规模 Qwen3-4B，分析器读学生失败轨迹和参考写反馈）；H_serve 迁移评测（高）；协同进化（中高：门控自动退火，分析器每次读当前失败）；预算公平对照（高：always、冻结池、多采样、同预算 SFT 都做了）；VALU（中：命题 1 与 VALU 的一阶内积论证同构，但只用于分析，不用于选择）；F2S（**直接冲突**：PSP 主张不做跨视角转换，D.4 给出了反例）。
  - LAHE 剩余空间：(a) F2S 是拆分成 H_serve 下合法的动作、重放验证后再做 SFT，与 D.4 的"整条轨迹 IS 跨视角"不同，但必须用实验证明不崩；(b) PSP 的 σ 放在任务开头整轮生效，LAHE 是在失败状态处局部干预、可回滚，并包含恢复委托和观察呈现；(c) 用 g_R 在多种干预类型之间做选择。PSP 只有门控，不做选择。
  - 可借用：d_t 与 ⟨G_0,G_σ⟩ 的度量代码思路；冻结池、多采样、去参考、always、SFT 初始化等对照设计；分析器提示模板；"在 val 上选 checkpoint"的协议。
  - 作为 baseline：**必须**。实现 GRPO + 门控 + 分析器（用 LAHE 同一 teacher 预算）；另做 SFT 版本"PSP-SFT"：对带 σ 成功的轨迹做拒绝采样，**保留 σ** 做 SFT，与 F2S 转换版本直接对比。这正对应 spec §4.4 的对照 1"原始提示监督"，要当作强基线，不能当作稻草人。
- 原文关键句："keeps the PI and moves it from the loss to the sampler"（Abstract）；"If too weak, it does not lift p⁺_x; and if too strong, what it teaches does not survive its removal."（§4.3）

## [2602.04942] Privileged Information Distillation for Language Models（π-Distill）
- 基本信息：v3 2026-02-16 / ServiceNow、Mila、Université de Montréal、McGill、HEC Montréal / 代码链接未在文中找到。
- 问题与动机：前沿模型隐藏 CoT，只暴露动作轨迹，标准蒸馏（SFT w/ CoT + RL）用不了。作者把前沿 agent 的动作轨迹当作训练期 PI，研究如何把"带 PI 能成功"转移到无 PI 的学生上。
- 方法：
  1. 同一组参数同时充当教师 π^T(o|s,I) 和学生 π^S(o|s)。
     - J_Teacher = E_{π^T}[R] − β·KL(π^T ‖ sg π^S)（Eq.2）。
     - J_Student = E_{π^T}[(π^S / sg π^T)·R] − β·KL(sg π^T ‖ π^S)（Eq.3）。
     - J = α·J_T + (1−α)·J_S（Eq.4）。可解释为同时做 E 步和 M 步的变分 EM（附录 A）。
  2. 另一变体 OPSD：J = E_{π^S}[R] − β·KL(π^S ‖ sg π^T)（Eq.5），即**奖励 + 反向 KL**。它与 Zhao 等人的纯蒸馏 OPSD 不同。
  3. 【自适应】否。PI 是每任务固定的，取 DeepSeek-chat-v3.1 最短成功轨迹，分三种：工具调用+参数、仅工具名、学生对该轨迹的自生成摘要。PI 不随学生错误变化，只在 τ-bench 的 300/500 个任务上可用。
  4. 【价值定义】没有在线打分，只给了两个**用 base 模型统计量算的预测因子**：初始 KL(π^T_base ‖ π^S_base)，以及效用 Δ = score(π^T_base) − score(π^S_base)（§7）。
  5. 泄露监控（D.1）：用关键词检测器（"hint""secret""privileged"等）计数，每次 −0.1。
- 实验设置：Qwen3-4B、Qwen3-8B、R1-Distill-Llama-8B（后者需先做 SFT w/ CoT）。环境为 τ-bench retail（500 train / 115 test，用户模拟器换成 Qwen-14B，删除 transfer_to_human 工具）、airline 50 题（OOD）、TravelPlanner（45 train / 180 test，改写了奖励）、GEM 7 个搜索 QA（OOD）。2×H100，3 个种子。分数取"连续 3 个 checkpoint 的最佳滑动平均"，附录 F 说明表中数字是各种子峰值的平均。
- 关键结果（Table 1）：
  - Qwen3-8B：TravelPlanner 上 π-Distill α=1 为 44.1，SFT w/ CoT + RL 为 32.3，RL 为 27.5，OPSD 为 37.5。τ-retail 上 α=0 为 31.1，SFT w/ CoT + RL 29.1，RL 23.9，OPSD 27.3。airline 上 OPSD 14.0 最高。
  - Qwen3-4B：retail 上 α=0 为 25.3 vs RL 15.2；TravelPlanner 上 α=0.5 为 33.8。
  - §7：初始 KL 越高，最终性能大体越低。α=0（只训学生）需要低 KL 且 Δ>0。α=1 可能出现 KL 塌缩（π^T≈π^S，教师学会忽略 PI，Fig.7）。α=0.5 最稳，16 个场景中 7 个最好、只有 1 个最差。OPSD 更依赖 PI 的信息量。
  - §8：β>0 在 21 个配置中的 17 个里最好。附录 A.2：参数共享是迁移的关键，只训 J_Teacher 就能提升学生。
  - 训练中泄露比例上升，但评测 π^S 时泄露 < 3% 且不随训练增长（Fig.13/14）。
- 【无提示评测】是，评测的是 π^S。
- 局限：作者承认 PI 来自前沿轨迹、模型 ≤ 8B、§7 只是观察性分析。我看到的问题：环境与奖励都改过；分数取峰值且似乎在 held-out 上选；α 无统一最优值。
- 与 LAHE 的关系：
  - 覆盖：F2S（中高）。学生项 J_Student 就是"在带 PI 的轨迹上训练无 PI 视角"，相当于学习型、带 IS 和 KL 的 F2S。LOHI 粒度（中）：三种 PI 粒度对应"信息密度"维度，但不自适应。H_serve 评测（高）。
  - 与 PSP D.4 的冲突：π-Distill 中跨视角训练（α=0）在低 KL 的 PI 上有效，PSP 在 AppWorld 指令上则崩溃。差别可能在 PI 形式（动作序列 vs 规则）、KL 方向和正则项。这说明 F2S 的可行性取决于干预引起的分布偏移大小。
  - LAHE 剩余空间：在学生失败状态上在线生成并选择干预；用 g_R 而非 base 统计量挑选；多种非提示类干预。
  - 可借用：把初始 KL 与 Δ 作为干预的**事前廉价预测因子**，作为 VALU 的对照；关键词泄露检测与评测期泄露统计；"参数共享使只训教师也能迁移"的结论（支持 PSP 式做法）。
  - 作为 baseline：建议。用 LAHE 候选干预的反馈文本作为 I，跑 α=0.5（RL 版）；SFT 版本可简化为 α=0 的拒绝采样。
- 原文关键句："maximizing PI utility while simultaneously mitigating the student-teacher distributional gap and preventing collapse is essential for effective learning"（§1）。

---

## [2601.18734] Self-Distilled Reasoner: On-Policy Self-Distillation for LLMs（OPSD）
- 基本信息：v3 2026-03-20 / UCLA、HKU、Meta Superintelligence Labs / 代码 https://github.com/siyan-zhao/OPSD
- 问题与动机：on-policy 蒸馏需要另一个更大的教师。作者认为模型看到参考解后能"合理化"它，于是让同一模型带参考解作为教师，在学生自己的 rollout 上给逐 token 的稠密监督。
- 方法：
  1. 学生 p_S(·|x) 采样 ŷ。教师 p_T(·|x, y⋆) 是同一模型，提示中加入参考解，并写"理解后用自己的方法解"（Fig.2），只做一次前向，不生成。
  2. 损失为 E_ŷ[(1/|ŷ|) Σ_n D(p_T(·|x,y⋆,ŷ_<n) ‖ p_S(·|x,ŷ_<n))]，全词表，梯度只经过学生（Eq.1/8）。
  3. 逐词表项截断：ℓ_{n,v} = p_T·f(p_S/p_T)，取 min(ℓ_{n,v}, τ)。原因是风格 token（"wait""so"等）的 KL 远高于数学 token（Table 5）。
  4. 另一种实现：采样 token 级优势 A_n = log p_T(ŷ_n) − log p_S(ŷ_n)，按策略梯度更新（Eq.9，附录 D）。
  5. 教师固定为初始策略。
  6. 【自适应】否，PI 是固定参考解，不读学生错误。【价值定义】无，不评价 PI。
- 实验设置：Qwen3-1.7B/4B/8B（instruct），OpenThoughts 数学 30K，LoRA r=64。OPSD 每题 1 条 rollout、1024 token、100 步；GRPO 每题 8 条、16k token、500 步。评测 AIME24/25、HMMT25，Avg@12。每 20 步评测一次取最好。
- 关键结果：
  - Table 2 平均分：1.7B 中 base 37.1、GRPO 37.7、OPSD 43.4、SFT 35.8；4B 中 61.2 / 62.7 / 63.6 / 58.6；8B 中 61.8 / 64.0 / 64.8 / 59.8。
  - Table 3：前向 KL 在第 50 步把 AIME25 从 36.7 提到 43.9，反向 KL 37.5，JSD 36.9。
  - Table 4：全词表蒸馏优于采样 token 版（AIME25 pass@8 84.1 vs 82.1）。Fig.4：去掉截断会出现性能崩溃。
- 【无提示评测】是，评测时只用学生提示。
- 局限：作者承认模型 ≤ 8B、没用正确性验证信号、题目过难时教师也无法合理化。我看到的问题：只做了单轮数学；checkpoint 在测试基准上挑；1.7B 提升大、4B/8B 只比 GRPO 高约 1 分。【多轮问题】PSP 用同一目标在 AppWorld 上训练，三个学生全部低于 base（PSP Table 1–3），说明该方法不能直接搬到多轮 agent。
- 与 LAHE 的关系：
  - 覆盖：低。属于"损失侧"使用特权信息，与 LOHI/F2S 的硬标签路线不同。
  - 对 LAHE 的价值主要是反面证据：F2S 应坚持在 H_serve 合法状态上用硬动作标签做 SFT，不能把学生拉向"带反馈的上下文分布"。
  - 可借用：风格 token 主导散度的发现提示 VALU 中 g_H 可能被格式和风格 token 主导，建议按 token 类别拆分 g_Rᵀg_H，或对动作 token 做 mask/截断。
  - 作为 baseline：可选，成本低。教师为"学生 + 干预反馈在上下文中"，在 AppWorld 上做 OPSD，预期失败，用来复现 PSP 的结论。
- 原文关键句："a sufficiently capable LLM can rationalize external privileged reasoning traces and teach its weaker self"（Abstract）。

## [2510.19807] Scaf-GRPO: Scaffolded Group Relative Policy Optimization（Scaf-GRPO）
- 基本信息：v2 2026-02-28，ICLR 2026 / HKUST、CUHK、HKU / 文中只说源码在补充材料中；SAGE 引用的仓库为 https://github.com/JIA-Lab-research/Scaf-GRPO
- 问题与动机：作者把"难题全错导致梯度消失"称为 learning cliff。前缀续写类方法（LUFFY 等）存在分布不匹配，并把模型锁在固定路径上。作者改为在 prompt 中给分层提示，提示只指方向，不限定路径。
- 方法：
  1. 指导豁免期：前 15% 的训练步不给提示，监控零奖励题的解出速度。速度停滞后仍全错的题被判为 true-hard。
  2. 三层提示 H = {knowledge, planning, solution}，每层 4 个递进条目。由 DeepSeek-R1 根据题目和标准解**离线一次性**生成（B.2）。
  3. 对全错组，确定性地按 K1..K4 → P1..P4 → S1..S4 累加提示，直到生成正确解，即"最小充分提示"。用这条带提示的成功轨迹**替换组内一条失败轨迹**；该轨迹的比率按 q⊕h⋆ 计算（Eq.4），其余轨迹仍按 q 计算，组内混合了两种上下文。
  4. 【自适应】弱。提示内容与学生的具体错误无关，只是每一步按当前能力选最低够用层级。【价值定义】隐式定义为"越抽象越好"，没有迁移度量。
- 实验设置：Qwen2.5-Math-1.5B/7B、Qwen2.5-7B、Llama-3.2-3B-Instruct、DeepSeek-R1-Distill-Qwen-1.5B。数据为 DeepScaleR 按初始通过率过滤后的子集（去掉 8/8 全对，"可解"类采样 50%，保留全部"太难"）。10 epoch，最大响应 2048，8×A100，KL=0。评测为贪心 pass@1，报告最佳 checkpoint。
- 关键结果：
  - Qwen2.5-Math-7B 均分（Table 1）：Scaf 50.9，LUFFY 46.6，GRPO 45.2；AIME24 从 30.0 升到 43.3（即"相对 +44.3%"，AIME 共 30 题，相当于多做对 4 题）。
  - 消融（Table 2）：只给 solution 层 48.4；不做逐条递进 47.7；去掉 knowledge 层 49.2。
  - Table 11：豁免期 0% 为 46.2，10–40% 在 49.5–50.9 之间。触发率 17.4%（Table 5）。提示由 Qwen2.5-72B 生成时为 49.0，由 R1 生成时为 50.9（Table 14）。
  - F.5 / Table 9：把带提示轨迹用于训练无提示视角（off-policy 比率 π(·|q)/π_old(·|q⊕h)），结果 47.3，高于 vanilla 45.2，低于 on-policy 的 50.9；clip ratio 明显更高（Fig.7）。
- 【无提示评测】文中没有明确声明，但提示只为训练集生成，评测基准本身不带提示。
- 局限：作者承认需要高质量分层提示，且只适用于可验证的结构化领域。我看到的问题：AIME 贪心单次评测方差大；单种子；最佳 checkpoint。在 SAGE 的复现（GPT-5.2 提示）中，Scaf-GRPO 在 3 个模型上都未超过 GRPO（ID 均分：Llama 21.5 vs 21.9，Qwen2.5 41.0 vs 41.1，Qwen3-4B 68.5 vs 68.7；SAGE Table 1），增益在复现中不稳定。
- 与 LAHE 的关系：
  - 覆盖：LOHI 的"反馈粒度阶梯"（高）。K/P/S 基本对应 LAHE 的"约束类别 / 机制提示 / 完整答案"，且已经有"从粗到细、取最小够用粒度"的规则。F2S（低，只有 F.5 的跨视角对照）。
  - LAHE 剩余空间：粒度选择由 VALU 决定而不是"最抽象够用"规则；干预基于学生失败状态生成；多轮。
  - 可借用：豁免期（先让学生自己学，再区分真难和伪难）；逐条递进；F.5 的 clip ratio 监控，作为 F2S 是否偏离分布的诊断。
  - 作为 baseline：建议，便宜。"最小充分粒度"规则：在每个失败状态从粗到细尝试，取第一个能成功的粒度，再做转换和 SFT，与 VALU 选粒度做对比。
- 原文关键句："our hints act as 'signposts' rather than 'railroads'"（§1）。

## [2602.03143] Self-Hinting Language Models Enhance Reinforcement Learning（SAGE）
- 基本信息：2026-02-03 / Microsoft Research + University of Amsterdam / 代码 https://github.com/BaohaoLiao/SAGE
- 问题与动机：GRPO 在稀疏 0/1 奖励下的退化是有限样本问题。作者把它刻画为"门是否打开"：组内出现混合结果的概率。目标是用特权提示提高这个概率，同时不改奖励定义。
- 方法：
  1. 提示 h ~ q_φ(h | x, τ⋆, ℓ) 是参考解的有损压缩，强度 ℓ ∈ {0..3}，ℓ=0 表示无提示。
  2. 生成器由**策略自身**（周期性刷新的当前或滞后副本）担任，提示词只给题目和标准解，生成 3 级提示（附录 B）。
  3. 【自适应】部分。生成器权重跟随策略变化，强度调度跟随表现变化，但**不读学生的错误 rollout**。
  4. 调度：SAGE 对每题从 ℓ=0 逐级尝试，直到组内出现正确解或到 L；SAGE-LIGHT 在 epoch 级用阈值 α=0.35 升级。损失在 log π_θ(y | x, h) 上计算（on-policy）。
  5. 【价值定义】理论只关心开门概率：u(p) = 1 − (1−p)^G − p^G 在 p=1/2 处取最大（命题 3.2）。最优提示分布应集中在使 p_θ(x,h) ≈ 1/2 的"校准提示"上，而这个集合依赖 θ，所以固定提示不可能一直最优（命题 3.3）。由 Jensen 不等式，均值不变时提示的随机性只会降低开门概率，因此每题每 epoch 只采一个提示（Remark 3.4）。
- 实验设置：Llama-3.2-3B-Instruct、Qwen2.5-7B-Instruct、Qwen3-4B-Instruct-2507；OpenR1-Math 15k（不按通过率过滤）。500 步，batch 128，每题 8 条（Qwen3 为 4 条），8×A100。每 50 步评测一次，报告最好结果。基线有 SFT、GRPO、LUFFY，以及用 GPT-5.2 提示复现的 Scaf-GRPO。
- 关键结果：
  - ID 均分（Table 1）：Llama 上 SAGE 23.9、GRPO 21.9、Scaf 21.5；Qwen2.5 上 42.3 / 41.1 / 41.0；Qwen3-4B 上 70.0 / 68.7 / 68.5。SFT 在三个模型上都低于 base（Qwen3-4B 为 41.5 vs 65.8）。
  - Table 2：训练全程未产生信号的 prompt 比例，Llama 上从 40.2% 降到 30.0%。
  - Qwen3-4B 在 4.5k 道极难题上（Table C.1 / Fig.5）：无提示 54.1，GPT-5 提示（ℓ=2）56.5，离线自提示 55.4，在线自提示 58.3（400 步）。离线多提示比离线单提示高 +0.9，在线比离线多提示再高 2.0。off-policy 变体（带提示采样、按无提示计算 log-prob）为 56.5，on-policy 为 59.2。
  - 训练耗时为 GRPO 的 2.3×（GRPO 基准 25.3 小时，Table 3）。
- 【无提示评测】是，"we only use hint during training"（§5）。
- 局限：作者承认延迟较高。我看到的问题：理论只保证"信号数量"，不保证迁移，这正是 HiLL 批评的点；最佳 checkpoint 在测试基准上选；强模型上增益约 1 分且未报告方差；提示模板中的桥接语"Here is a hint to help you"按 HiLL 的观察会增加依赖。
- 与 LAHE 的关系：
  - 覆盖：LOHI（中：强度分级 + 在线生成器）；协同进化（中：提示生成器就是当前学生）；VALU（低：目标是 p≈1/2，相当于 spec 中的 "Trainable Rate" 基线）。
  - LAHE 剩余空间：用 g_R 衡量迁移价值，而不是用开门概率；基于学生失败轨迹生成；多轮。
  - 可借用：命题 3.3 为"可训练轨迹比例"基线提供理论依据，说明这个基线是有理论支撑的强对照；"在线优于多样化离线"的消融设计（区分自适应和单纯多样性）。
  - 作为 baseline：作为 GEPA-Trainable Rate 的理论化版本。按 u(p̂) 选干预，与 VALU 对比。
- 原文关键句："hints only increase within-group outcome diversity under finite sampling, preventing GRPO advantages from collapsing under sparse rewards"（Abstract）。

## 本组小结

### 四个核查点汇总
| 论文 | 提示按学生当前错误生成？ | 提示的价值/奖励 | 无提示评测 | 训练时提示留在上下文？ |
|---|---|---|---|---|
| HiLL | 是（读一条错误 rollout + 参考解，hinter 用 RL 训练） | s(p̂_h;G)·exp(−max(ρ̂_c,0)/T)，ρ 为 hint reliance | 是 | 是 |
| PSP | 是（分析器读本组失败 + 参考轨迹，每次重写） | 无奖励，只有门控 p̂<γ；用 d_t 和 ⟨G_0,G_σ⟩ 做分析 | 是（val 选 ckpt） | 是 |
| π-Distill | 否（固定 PI，三种粒度） | 无；事后用 base 的 KL 与 Δ 预测效果 | 是 | 教师项留，学生项去掉（IS） |
| OPSD | 否（固定参考解） | 无 | 是 | 否（损失侧蒸馏） |
| Scaf-GRPO | 否（离线分层，按最小充分层级取） | 隐式偏好"越抽象越好" | 文中未明确声明 | 是（组内混合上下文） |
| SAGE | 部分（生成器为当前策略，不读错误） | 开门概率 u(p)，目标 p≈1/2 | 是 | 是 |

### 对 LAHE 创新性的威胁（按严重程度排序）
1. **PSP（最严重）**：与 LAHE 计划的环境（AppWorld）和学生规模（Qwen3-4B）相同。"读学生失败 + 参考 → 样本级、动态反馈 → 训练 → 无提示评测"这条主线已经完成，对照组也做得较全（always、冻结池、多采样、同预算 SFT、SFT 初始化）。另外两点直接冲击 LAHE：
   - D.4 显示"在 PI 引导轨迹上训练无提示视角"会崩溃，与 F2S 的核心主张冲突。
   - 冻结指令池（64 条）得到 20.7，在线 PSP 为 21.8（Table 8）。"按当前学生自适应"本身的增益只约 1 分，大部分来自多样性。
2. **HiLL**：在单轮数学上已经实现了"根据当前错误生成反馈"加"按对无提示策略的迁移价值给反馈打分"，并且 hinter 与学生共训。LOHI 的"自适应粒度"和 VALU 的"迁移导向评分"在概念上都被占用。ρ 只需两次前向，计算远比 VALU 的梯度内积便宜。LAHE 必须在同等计算下证明 VALU 优于 ρ。
3. **π-Distill**：跨视角学生项已经是一种学习型的 F2S，并且给出了何时有效的条件（低 KL、Δ>0）。LAHE 的 F2S 不能声称首创"把特权轨迹迁移到无特权策略"。
4. **Scaf-GRPO / SAGE**："约束类别 / 机制提示 / 完整答案"式粒度阶梯、"最小充分提示"、"按 p≈1/2 校准提示强度"都已存在，并有理论依据（SAGE 命题 3.3）。LOHI 的反馈粒度维度单独不足以构成创新。
5. **OPSD**：威胁低。主要价值是提供"损失侧使用特权信息在多轮 agent 上会失败"的反面证据（经 PSP 验证）。

### LAHE 仍然具体剩下的空间
- 六篇都把特权信息放在**任务开头**（prompt 或 system），整条轨迹生效。没有一篇在多轮轨迹的**失败状态处局部介入、回滚并重放**，也没有一篇涉及错误恢复委托（自动恢复 / 学生重试 / 回退）或观察呈现这类非提示干预。
- 没有一篇用**独立 H_serve 参考任务上的奖励梯度 g_R** 在多种干预之间做选择。HiLL 用同一轨迹的似然比；PSP 只用 ⟨G_0,G_σ⟩ 解释现象，不做选择。
- 六篇都是 RL（OPSD 是蒸馏）。没有一篇采用"固定预算一次 SFT + 合法动作级转换 + 转换产出率统计"的流程。
- 能成立的创新表述应当是"状态局部、多类型的训练期干预 + 基于部署奖励梯度的选择 + 动作级合法转换"的组合。必须用 PSP、HiLL-ρ、SAGE-u(p)、Scaf 最小粒度这四个基线在同预算下证明这个组合有增益。

### LAHE 最值得借用的东西
- PSP 的 d_t 和 ⟨G_0,G_σ⟩/‖G_σ‖²。它们可以在 LoRA 子空间低成本算出，可作为"VALU-self"消融（用同轨迹无提示 score 代替 g_R），检验独立参考集 g_R 是否必要。HiLL 的 ρ 就是 Σ_t d_t 的 token 级版本，两者可统一成一个"依赖度"诊断。
- PSP 的对照设计：冻结指令池（区分自适应和多样性）、128 vs 8 采样（区分额外采样预算）、去掉参考、always、同预算 SFT、SFT 初始化。前两项应直接加入 LAHE 的 Go/No-Go 判据（spec 中"只测试 LOHI 核心现象"那一阶段，约第 754–775 行）。
- HiLL 附录 B 的发现：去掉"Here is a hint"之类的桥接语可以降低依赖。π-Distill 的关键词泄露检测，以及"评测期泄露率"指标。
- Scaf-GRPO 的豁免期和 clip ratio 监控；OPSD 的风格 token 主导现象（g_H 需要按 token 类别检查）。
- 协议：在验证集上选 checkpoint（PSP）。HiLL、SAGE、OPSD、Scaf 都在测试基准上选 checkpoint，LAHE 应避免。

### 发现的 LAHE 方法与理论缺陷
1. **F2S 的跨视角风险没有被处理**。PSP D.4（崩溃）、Scaf F.5（47.3 vs 50.9）、SAGE 消融（56.5 vs 59.2）三处独立证据都显示：在带提示轨迹上训练无提示视角，效果比保留提示差，多轮场景下甚至会崩溃。F2S 本质上是跨视角 SFT，spec 把"原始提示监督"列为对照 1，但没有预判它可能更强。建议在 T05 之前先做一个最小实验：同一批干预成功轨迹，比较"保留反馈训练"和"F2S 转换训练"在 H_serve 下的效果。
2. **合法不等于可学**。PSP Fig.7 显示，σ 决定的那一轮（也就是纠错动作本身）对无提示视角的一阶贡献中位数为 −0.05，迁移几乎全部来自学生本来就会写的轮次。F2S 的样本恰好集中在这些决定性纠错动作上。"H_serve 下信息可得"只保证合法性，不保证学生能学会。建议转换时保留整条轨迹中的非决定性动作，并按 d_t 分层报告 conversion yield 和 VALU。
3. **VALU 的一阶论证没有理论新意**。spec Eq.(4) 的泰勒一阶推导与 PSP 命题 1（Eq.10）同构，HiLL 命题 1 也是同类局部论证。spec 已承认这只是局部、单步的结论，论文中不应把它作为理论贡献，只能作为工程上的选择准则。
4. **"按学生当前需求自适应"的证据偏弱**。PSP 冻结池几乎追平在线；SAGE 在线比多样化离线高 2.0（单模型、单设置）。LAHE 若以自适应为卖点，需要做"多样性匹配"的冻结干预池对照。
5. **SFT 与 RL 的设定差异**。本组正面结果大多来自 GRPO。PSP Table 9/10 显示，同预算下 SFT 与 PSP 接近，而且从 SFT 初始化后 PSP 与 GRPO 持平，增益集中在 base 成功率很低的学生上。Qwen3-4B 在 AppWorld 上 test-normal TGC 只有 5.4，属于这种情况，对 LAHE 有利。但 LAHE 只做一次 SFT，可能利用不到失败样本的负信号（π-Distill 附录 A.2 认为负样本很重要）。
6. **结果冲突需要在实验中显式控制**。PSP 中 OPSD 和 GRPO+OPSD 都低于 GRPO，而 π-Distill 中 OPSD（奖励 + 反向 KL）明显高于 RL。差异可能来自 KL 方向、是否保留奖励项、PI 形式。LAHE 若引用"蒸馏路线在多轮 agent 上失败"，应注明这一条件。
