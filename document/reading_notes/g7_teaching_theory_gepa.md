# g7 精读笔记：教学理论来源（L2T / PAIRED / ALP-GMM）+ Harness 搜索器 GEPA

读者任务说明见 `_brief_for_readers.md`。四篇全文已读（GEPA 附录 K/L/M 主要是优化后 prompt 全文，抽读）。页码按 PDF 页脚，节号按原文。

---

## [1805.03643] Learning to Teach（L2T）
- 基本信息：ICLR 2018；中国科大 + Microsoft Research（Fan, Tian, Qin, Li, Liu）；文中未给代码链接（实现用 Theano，CIFAR 部分基于公开 Lasagne 实现）。
- 问题与动机：课程学习/SPL 依赖人工难度启发式，machine teaching 依赖已知 oracle 模型。作者把"教"形式化为 teacher 为 student 选择训练数据、损失函数或假设空间，并用 student 的学习结果作为奖励，用 RL 训练 teacher。
- 方法：
  - 总目标（式 2）：min_{D,L,Ω} M(µ(D,L,Ω), D_test)。论文只实例化"数据教学"（A = D）。
  - 状态 s_t = (D_t, f_t)。特征 g(s) 三类（§4.2、§8.3.1）：数据特征（标签 one-hot，IMDB 加句长）；学生模型特征（当前迭代数、历史平均训练 loss、最佳验证 loss，均归一化到 [0,1]）；数据×模型组合特征（各类预测概率、样本 loss 在 mini-batch 内的排名、margin 排名）。维度 MNIST/CIFAR 为 25，IMDB 为 10。
  - 动作：对随机到达的 mini-batch，逐样本做保留/丢弃 a_m ∈ {0,1}。
  - 奖励：终端奖励 r_T = −log(i_τ / T')，i_τ 是 held-out dev 准确率首次超过阈值 τ 的 mini-batch 序号，T' 为预设最大迭代数；中间 r_t = 0（§4.2）。奖励表示的是学生"多快学会"，要完整跑完一次学生训练才得到一个奖励。§5.4 改用训练 15 epoch 后的 dev 准确率作为终端奖励。
  - 优化：REINFORCE，∇θ ≈ Σ_t ∇θ log φθ(a_t|s_t)·r_T，基线为历史 episode 奖励的滑动平均；teacher 是 d×12×1 的三层网络（§4.3、§8.2）。
  - 公平控制：student 只在累计满 M 个被选中的样本后才更新一次，保证收敛速度只由数据质量决定，而不是更新频率（§5.1.2）。
- 实验设置：MNIST(MLP)、CIFAR-10(ResNet32/110)、IMDB(LSTM)；基线 NoTeach、SPL、RandTeach（按 L2T 每个 epoch 的过滤比例随机过滤）；teacher 在一半训练数据上训练，固定后在另一半上教新 student；另做跨架构、跨数据集迁移；5 次重复。
- 关键结果：
  - MNIST 达到 0.96 准确率只需 NoTeach 约 45% 的有效训练数据；CIFAR-10、IMDB 的对应比例"约 50% 和 75%"（§5.2，图 2）。
  - IMDB 最终准确率：NoTeach 88.54% / SPL 88.80% / L2T 89.46%，比 SPL 高 0.6 点以上，p < 0.001（表 1）。
  - MLP@MNIST 上训练的 teacher 能教 ResNet32@CIFAR-10，反向也可（图 4）；计入特征计算后墙钟时间也更短（图 5）。
  - 学到的策略随学生而变：图像任务中后期过滤更多数据并保留难样本；LSTM 上则由易到难（§5.2.1，图 3）。
  - 去掉学生模型特征或组合特征，性能退回 NoTeach；去掉数据特征影响小（§8.3.2，图 6）。teacher 约 50 个 episode 后可用（§8.4，图 7）。
- 局限：作者承认只做了数据教学，缺少一致性、泛化等理论。我看到的：每个奖励需要一次完整 student 训练（teacher 要约 50 次），换成 LLM 不可行；动作只是筛选已有静态样本，不生成新数据；任务都是小规模监督分类。
- 与 LAHE 的关系：
  - 覆盖：协同进化循环的总框架（teacher 按 student 学习结果调整训练输入）和 VALU 的目标定义。重合度：概念层面高，机制层面低。"按学生学习需要优化训练期输入"本身已被 L2T 形式化（还提到损失函数教学、假设空间教学），不能当作新意。
  - 差异空间：(1) 动作空间不同。L2T 从已有数据中选样本；LAHE 改交互环境（反馈粒度、错误恢复委托、观察呈现），让 student 自己产生新的、经环境验证的轨迹，并用 F2S 剔除依赖隐藏信息的样本。(2) 反馈信号不同。L2T 用真实训练结果（稀疏，需要多次完整训练）；LAHE 用 −g_Rᵀg_H 一阶代理，单次估计，不训练 teacher 策略。(3) LAHE 不追求可迁移的 teacher 策略，每轮针对当前 θ 重选。
  - 可借用：RandTeach 式对照（按 LAHE 选中干预的数量和类型分布随机抽干预）；"有效样本数/更新步数对齐"的预算控制；"学生模型特征和组合特征最关键"的结论，可指导 GEPA 反思集写入学生状态（样本 loss 排名、当前 H_serve 成功率）。
  - 警示：L2T 显示最优教学随训练阶段变化（后期更偏难样本）。这说明在 θ_t 处算出的 ΔU 只在一轮 SFT 的早期有效，LAHE 目前没处理轮内漂移（见本组小结缺陷 1）。
  - Baseline：不必复现 RL teacher（成本太高）。建议做"L2T-lite"：Harness 不变，只用 L2T 式样本级特征（loss 排名、margin）对 H_0 产生的样本做保留/丢弃，再做同预算 SFT。它用来分离"改环境"和"选数据"各自的贡献。
- 原文关键句："we set the reward to be related with how fast the student model learns"（§4.2，p.6）；"The model features and the combined features are critical to the success of L2T policy"（§8.3.2，p.15）。

---

## [2012.02096] Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design（PAIRED）
- 基本信息：NeurIPS 2020；UC Berkeley BAIR + Google Research（Dennis, Jaques, Vinitsky, Bayen, Russell, Critch, Levine）；代码 https://github.com/google-research/google-research/tree/master/social_rl/ 。注：spec §11 把标题写成 "PAIRED: Unsupervised Environment Design by Regret"，与原文标题不符，引用需更正。
- 问题与动机：提出 UED，即给定带自由参数 Θ 的欠定环境（UPOMDP），自动生成适合当前策略继续学习的环境分布。Domain randomization（DR）不会随学习进度调整难度；minimax 对抗会生成不可解环境。
- 方法：
  - 环境策略 Λ: Π → Δ(Θ^T)。DR、minimax、minimax regret 分别对应决策论里的"不充分理由原则"、maximin、Savage 的 minimax regret（§3，表 1/2）。
  - regret：REGRET^θ(π^P, π^A) = U^θ(π^A) − U^θ(π^P)（式 1）。实现时用 max_{τ^A} U^θ(τ^A) − E_{τ^P}[U^θ(τ^P)]，即 antagonist 多条轨迹的最大值减 protagonist 的平均值，用于降噪（§4）。
  - Algorithm 1：adversary 生成 θ；protagonist 奖励为 −REGRET，antagonist 和 adversary 奖励为 +REGRET；全部用 PPO。
  - "可解但有挑战"的来源（§4）：环境不可解时双方都失败，regret≈0，adversary 拿不到分；只有 antagonist 能解、protagonist 不能解时 adversary 才得分。如果奖励含效率项（越快完成分越高），antagonist 在更容易的环境里得分更高，所以 adversary 偏好"protagonist 刚好不会的最简单任务"，作者类比为最近发展区（ZPD）。protagonist 学会后 adversary 被迫加难，形成课程。
  - 理论保证的前提：
    - 定理 1：所有可达奖励分为 SUCCESS [S_min,S_max] 与 FAILURE [F_min,F_max] 两类，类内跨度都小于类间间隔 S_min − F_max，且存在"凡是可能成功就成功"的策略；此时 minimax regret 会选出这样的策略。附录 C 用两个收益表说明 maximin 和期望最大化都没有这一性质。
    - 定理 2：三方处于 Nash 均衡，且 (π^A, θ) 联合构成对 π^P 的最佳响应（即 adversary 与 antagonist 能协调）；此时 π^P 是 minimax regret 策略。作者明说"multi-agent learning may not always converge"，算法本身无收敛保证。
    - 附录 D：去掉协调假设，Nash 均衡下 protagonist 在每个参数化上不差于 antagonist。
- 实验设置：MiniGrid 15×15 部分可观测导航，adversary 依次放 agent、goal 和最多 50 个障碍；MuJoCo hopper，adversary 施加关节扭矩。基线 DR、minimax、PBT minimax（作为 POET 的近似）。5 个 seed；共享超参对所有方法同等扫描（附录 F）。
- 关键结果：
  - 只有 PAIRED 让可通行最短路径长度持续上升，student 能解的迷宫路径也最长（§5.1.2，图 2）。
  - 零样本迁移：Labyrinth 上 PAIRED 40%、minimax 10%、DR 0%；Maze 上 18%、0%、0%（§5.1.3，图 3）。
  - Hopper：撤掉强度限制后 minimax 把 agent 奖励压到 0；PAIRED 保持可解，对质量/摩擦变化更鲁棒（§5.2，图 4）。
  - 打破协调假设的 PBT 版和 Flexible 版在复杂度和迁移上都更差（附录 E.1，图 5/6）。
  - agent 自己优化 regret 对行为复杂度不如直接优化环境奖励（作者认为 regret 噪声大），但迁移实验用的是优化 regret 的 agent（附录 E.2）。
  - adversary 参数化很关键：另一种参数化的 solved path length ≈2，正式版 ≈15；作者建议随机初始化的 adversary 也应能产生可行环境。最佳配置都用了非负 regret max(0, REGRET)（附录 F.1.2）。
- 局限：作者承认收敛无保证、需要更多领域验证。我看到的：regret 用一个同样在学习的 antagonist 近似最优策略，近似质量取决于 antagonist；每个环境要双方多次 rollout；只在网格导航和 hopper 上验证；全是 RL，不涉及 SFT。
- 与 LAHE 的关系：
  - 覆盖：LOHI（训练期环境按 student 当前能力调整）和 H_serve 迁移评测（训练环境与固定的迁移测试环境分开）。重合度中。PAIRED 已提出"训练环境服务于学习，评价看固定新环境上的零样本迁移"，LAHE 的 H_train/H_serve 叙事要引用它并说明区别。
  - 差异空间：(1) PAIRED 改任务本身（环境参数 θ）；LAHE 不改任务，只改同一任务的反馈、恢复和观察通道，并要求监督样本在 H_serve 下合法（F2S），PAIRED 没有这个问题。(2) PAIRED 的信号是两个 agent 的表现差；LAHE 的信号是梯度内积。(3) LAHE 没有博弈和均衡，PAIRED 的定理不能沿用（spec §11 已注明"仅作思想启发"）。
  - 可借用：(a) regret 式代理信号："更强模型（教师 LLM）在候选 H 下的成功率 − student 成功率"，挑出 student 做不到但可解的失败状态，成本远低于梯度计算；(b) ZPD 原则用于 LOHI 粒度选择：优先选能让 student 自己修复的最弱提示；(c) 候选空间设计原则：随机提出的原子编辑应大多合法，否则搜索没有信号；(d) 非负截断降噪。
  - Baseline：建议加 "Regret-proxy selector"。在同一原子编辑候选集上，对配对重放的失败状态计算"教师成功 − student 成功"，用它选干预，其余流程（F2S、SFT、H_serve 评测）不变，与 VALU 同预算比较。如果它与 VALU 打平，VALU 的梯度计算就难以证明值得。
- 原文关键句："regret incentivizes the adversary to propose tasks within the agent's 'zone of proximal development'"（§4，p.6）；"Though multi-agent learning may not always converge"（§4，p.6）。

---

## [1910.07224] Teacher algorithms for curriculum learning of Deep RL in continuously parameterized environments（ALP-GMM）
- 基本信息：arXiv 2019-10，原文标注 3rd Conference on Robot Learning (CoRL 2019), Osaka；Inria + Microsoft Research（Portelas, Colas, Hofmann, Oudeyer）；代码 https://github.com/flowersteam/teachDeepRL 。注：spec §11 写作 "ALP-GMM: Automatic Curriculum Learning for Deep RL (CoRL 2020)"，标题和年份都与本文不符，需核对后更正。
- 问题与动机：strategic student 问题。teacher 在连续参数空间里依次采样任务分布，使黑盒 DRL student 在整个空间上的平均能力最大。空间里可能有大片不可学区域和无关维度，teacher 事先不知道 student 能力。
- 方法：
  - CTS 目标（式 1）：max ∫_P w_p · c_p^K dp；实验中 w_p = 1、每个参数只采 1 个任务（m = 1）。teacher 只看 (p, r) 历史库 H，看不到 student 内部状态（§3）。
  - ALP 定义（式 2）：对新采样参数 p_new 及其回报 r_new，用 KD-tree 在全部历史中找欧氏最近的已采样参数 p_old（回报 r_old），alp_new = |r_new − r_old|。取绝对值是为了能发现 student 在已掌握区域上的能力下降（遗忘）（§4.1）。
  - GMM 只在最近 250 个 (p, ALP) 对上拟合，组件数 2..10 用 AIC 选；按各高斯的平均 ALP 成比例选高斯再从中采样（EXP4 式 bandit）；另有 20% 随机采样做探索（Algorithm 1）。
  - 对照 teacher：RIAC（按 ALP 把空间切成超盒）、Covar-GMM（用时间与回报的正协方差近似正 LP，忽略负 LP）、Oracle（专家设计的滑动窗口）、Random。
- 实验设置：BipedalWalker 的 Stump Tracks（2D）和 Hexagon Tracks（12D，其中 2 维是无关的颜色）；student 为 SAC；三种体型（短腿、默认、四足）；32 seed；Stump 20M 步，Hexagon 80M 步；评测用 50 个固定任务分布，回报 > 230 记为掌握；训练不需要阈值。
- 关键结果：
  - Short agents：ALP-GMM 14.9%、Covar-GMM 10.6%、RIAC 8.6%，Oracle > 20%（§5.1，图 3）。
  - Default walker：ALP-GMM 显著优于 Oracle（p < 0.04）、RIAC（p < 0.01）和 Covar-GMM（p < 0.01）。四足体型上 Random 已接近 100%，各方法无显著差（§5.1）。
  - 不可行任务比例增大（表 1，stump 高度上限 3→4→5）：ALP-GMM 39.6±9.6 → 38.6±11.6（p = 0.71）→ 34.3±15.8（p = 0.12）；RIAC 32.1 → 23.2 → 20.5。
  - Hexagon：ALP-GMM 80%，Oracle 68%（p < 0.02）（§5.3，图 4）。
  - Oracle 因窗口滑向难区而遗忘简单任务（§5.1，附录 C）。在无 DRL 的玩具空间上 Covar-GMM 反而略优于 ALP-GMM（附录 A）。
- 局限：作者只研究了 m = 1、w_p = 1 的设置。我看到的：ALP 需要参数空间上有意义的距离，且同一区域要被反复采样；它是事后信号，必须先训练才看得到进度；需要数百万步交互；绝对值让进步和遗忘得到同样的分。
- 能否作为 LAHE 的低成本替代学习信号：
  - 不能直接替代 VALU 来挑 Harness 编辑。VALU 是事前预测"用这批数据训练会带来多少帮助"；ALP 是事后观测"训练之后这个区域的回报变了多少"。LAHE 每轮只做一次 SFT，Phase 4 只要求 ≥3 轮，可用来估计 ALP 的点太少；Harness 编辑是离散的，最近邻距离没有定义。
  - 可以作为任务/失败类别层面的预算分配信号。把"失败类别 × app"当作离散臂，ALP_c = |SR_t(c; H_serve) − SR_{t−1}(c; H_serve)|，决定下一轮把干预预算投向哪些类别。它复用每轮本来就要做的 H_serve 评测，额外成本接近零。
  - 可以作为 VALU 的事后校准标签：训练后测到的类别级实际进步，可用于检验上一轮 ΔU 预测的排序（ΔU 与实际 LP 的秩相关），比只用一步更新验证更接近最终目标。
- 与 LAHE 的关系：
  - 覆盖：协同进化循环中"选择学习需求"这一步。重合度低。ALP-GMM 只选任务分布，不改反馈或交互，也没有监督转换。
  - 可借用：20% 随机探索、只用近期窗口拟合、用绝对值监控 H_serve 上的回退。
  - Baseline：建议加 "GEPA-ALP"：按类别级 ALP 分配候选预算，候选内部仍按执行成功率选。用来证明 VALU 的样本级梯度信号优于类别级进度信号。
- 原文关键句："ALP gives a richer signal than (positive) LP as it enables the teacher to detect when a student is losing competence on a previously mastered parameter subspace"（§4.1，p.3）；"As students are considered as black-box learners, the teacher solely relies on its database history H"（§3，p.3）。

---

## [2507.19457] GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning（GEPA，核心论文）
- 基本信息：arXiv v2 2026-02-14，ICLR 2026 Oral；UC Berkeley、Stanford、BespokeLabs.ai、Notre Dame、Databricks、MIT（Agrawal, Tan, …, Zaharia, Khattab）；代码 https://github.com/gepa-ai/gepa 。
- 问题与动机：GRPO 等 RLVR 方法通常需要数万 rollouts。rollout 可以序列化成自然语言轨迹（含评测器内部信息，如编译错误），LLM 可以通过反思直接从中学习。问题定义（式 2）：在 #rollouts ≤ B 的约束下最大化 held-out 表现。GEPA 只优化各模块 prompt Π，权重 Θ 冻结。
- 算法流程（Algorithm 1，§3）：
  1. 把 D_train 分成 D_feedback（产生学习信号）和 D_pareto（|D_pareto| = n_pareto，只用于选择）。候选池 P = [Φ]，并记录父节点。
  2. 基础候选在 D_pareto 每个实例上打分，形成分数矩阵 S。
  3. 循环到预算耗尽：SelectCandidate（Pareto）→ SelectModule（round-robin）→ 从 D_feedback 采 minibatch（实验中 b = 3）→ 用 µ_f 收集分数、文本反馈和轨迹 → reflection LM 按 meta prompt（附录 C）写新指令 → 在同一 minibatch 上比较新旧平均分 σ' 与 σ → 若提高，加入 P 并在全量 D_pareto 上评测。
  4. 返回 D_pareto 平均分最高的候选。
  5. Merge（附录 D.1，Algorithm 3/4）：两个候选有共同祖先、各自改了不相交的模块、都 Pareto 最优、都优于祖先时，按模块拼接；每次运行最多调用 5 次，条件严格，所以很少触发。
- Pareto 候选选择（Algorithm 2，§3.1）：对 D_pareto 每个实例 i，取所有候选的最高分 s*[i]，记录达到该分的候选集合；删除被其他候选严格支配的候选；对剩余候选按"在多少个实例上是最优"的次数 f 成比例随机采样。目的是避免一直改当前全局最优而卡在局部最优（图 6）。消融（表 3，Qwen3 8B）：GEPA +12.44，SelectBestCandidate +6.05，BeamSearch(N=4) +5.11。
- 反思数据集：µ_f 返回数值分数加 feedback_text。各任务的文本反馈分别是：HotpotQA/HoVer 中每一跳仍缺失的文档；IFBench 中已满足和未满足的约束；PUPA 中质量分与 PII 泄漏分的拆解；kernel 任务中编译错误和 profiling，还可按错误信息检索手册段落注入（§5.1）。反馈可以按模块给出；没有执行反馈时，也可把人工写的评分理由作为 feedback_text（§3）。meta prompt 要求从输入、输出和反馈中归纳任务细节、领域事实和可泛化策略（附录 C）。文中未找到 reflection LM 用的是哪个模型的说明。
- Rollout 预算：一次 rollout = 调用 Φ 一次加 µ 评测一次（§2）。GEPA 的预算与 MIPROv2（auto=heavy）逐任务对齐，偏差 ≤ 10.15%（附录 E.4）；Qwen3 8B 上 GEPA 总 rollouts 为 1839–7051（表 1）。大部分预算花在 D_pareto 验证上；只算训练 rollouts，达到最优需 79–737 次；追平 GRPO 最佳验证分在四个任务上只需 102、32、6、179 次训练 rollouts（§4 Obs.1）。reflection LM 调用 17–92 次（表 4）。GPT-4.1 mini 上 GEPA 全部实验花费 $86（附录 E.3）。数据量：HotpotQA/IFBench/HoVer 为 train 150、val 300、test 300（IFBench test 294）；PUPA 为 111/111/221；AIME 用 2022–2024 共 90 题平分 train/val。
- 与 GRPO 对比（Qwen3 8B，表 1）：GRPO 固定 24,000 rollouts（LoRA r=16、α=64、500 步、group 12、batch 48、每 20 步验证做早停；附录 E.4）。
  - HotpotQA 62.33 vs 43.33；IFBench 38.61 vs 35.88；HoVer 52.33 vs 38.67；PUPA 91.85 vs 86.66；LiveBench-Math 51.95 vs 51.26；AIME-2025 32.00 vs 38.00（只有这一项 GRPO 胜）。
  - Aggregate：Baseline 45.23；GEPA 54.85（+9.62）；GRPO 48.91（+3.68）；MIPROv2 47.84（+2.61）。
  - GEPA 追平 GRPO 最佳验证分所需 rollouts 为 243、402、330、1143、1179、306，作者称样本效率最高 78×（Obs.1）。
  - 全参数微调版 GRPO 在 2-hop HoVer 上差距相近（图 11）。
  - GEPA+Merge 在 Qwen3 8B 的 IFBench 上降到 28.23，作者归因于超参没有针对 Qwen 单独调（Obs.5）。
- 其他结果：GPT-4.1 mini 上 aggregate GEPA +12.19、GEPA+Merge +13.33、MIPROv2 +5.64、TextGrad +6.11、Trace +3.27（表 2）；在 Qwen3 8B 上优化的 prompt 直接用于 GPT-4.1 mini，aggregate +9.00；GEPA 的 prompt 比 MIPROv2 最多短 9.2×（Obs.4）；NPUEval 平均向量利用率从 Sequential10 的 4.25% 提到 30.52%（图 7）；奖励取反做对抗搜索，把 GPT-5 Mini 在 AIME-2025 上的 pass@1 从 76% 降到 10%（§5.2）。

- 能否接入非执行成功率的标量/文本反馈：
  - 接口上可以。µ 定义为任意 Y × M → [0,1] 的指标，µ_f 返回"分数 + 文本"；PUPA 的质量与泄漏组合分就不是执行成功率；人工评语也能作为文本。LAHE 可以把归一化后的 ΔU 当分数，把失败类别、配对重放差异、无效样本原因、置信区间写进 feedback_text（与 spec §Phase 3 的 Adapter 设计一致）。
  - 但有三处要改，不能照 spec 第 690 行说的"初期不用修改 GEPA 本身的搜索逻辑"：
    1. Pareto 选择按实例取最高分，要求分数是逐实例的。U(H) = −g_Rᵀ Σ_i g_{h_i} 对样本线性可分，可以拆成每个失败状态的 −g_Rᵀ g_{h_i}，所以技术上能做 Pareto。但逐样本内积比聚合内积噪声大得多，"每个实例取最大"会放大噪声，留在前沿上的可能只是噪声冠军。
    2. 接受规则只看 b = 3 的 minibatch 平均分有没有提高。ΔU 噪声大时，这条规则会接受很多假阳性候选，需要改成"超过噪声带"或配对 bootstrap 后才接受。
    3. GEPA 假设评测器不随时间变化，分数矩阵 S 可一直复用。LAHE 中 θ 每轮更新、g_R 重算，ΔU 的量纲和符号都会变，跨轮不可比；每轮必须清空或重评 S 和 Pareto 前沿，并在轮内重新归一化到 [0,1]。
  - 预算口径要重定义：GEPA 的主要成本是 D_pareto 上的 rollout；LAHE 每次"评测"包括配对重放、监督转换和梯度计算，单次成本远高于一次 rollout。需要缩小 D_pareto，或采用作者在 Obs.1 中提出的动态验证子集。
- 局限：作者承认验证集评测占了大部分预算，Merge 的预算分配和调用时机需要研究，推理时搜索结果是初步的。我看到的：论文只优化文本 prompt（代码只出现在推理时搜索场景），没有 hooks 或控制流编辑；Pareto 基于单一指标的逐实例分数，不处理多目标约束；文中未找到多 seed 或置信区间报告，表 1/2 都是单次结果。
- 与 LAHE 的关系：
  - 覆盖：协同进化循环里的"提议 + 选择"环节，以及预算公平对照的协议。作为工具重合度高；作为创新威胁，主要威胁在动机和 baseline，不在机制。
  - 差异空间：GEPA 的目标是候选在冻结模型下的任务分数；LAHE 把目标换成"候选产生的数据对模型训练的价值"，并在训练后、固定 H_serve 下评测。GEPA 不更新权重，也不关心 H_train 与 H_serve 的区别。
  - 关键威胁：表 1 显示在 Qwen3 8B 上，几千次 rollout 的 prompt 优化比 24k rollouts 的 GRPO 收益更大（+9.62 vs +3.68）。审稿人会问：为什么不直接用 GEPA 优化 H_serve，而要通过训练期 Harness 改模型？LAHE 固定 H_serve 的前提需要给出实际理由（部署 Harness 由产品方固定，或多个 Harness 共享同一模型），并且必须报告"GEPA 直接优化 H_serve、不训练"的同预算结果，以及两者叠加的结果。GRPO 只有 +3.68 也提示：一轮 SFT 的效应量可能很小，LAHE 需要事先做功效分析，并报告多 seed 结果。
  - 可借用：GEPAAdapter 接口；meta prompt；Pareto 采样与 Merge；预算对齐协议（先记录对照方法的实际消耗再截断本方法）；训练 rollouts 与验证 rollouts 分开记账；按错误信息检索文档注入反馈（可对应 LOHI 的"机制提示"粒度）；奖励取反的对抗搜索可用来给 H_serve 生成回归压力测试集。
  - Baseline：GEPA-Execution（spec 已列）应严格按 GEPA 原算法实现：µ = 候选 Harness 下的任务成功率，用选中 Harness 的成功轨迹做同预算 SFT，预算按 GPU 秒 + token + 教师调用统一计价，不用 GEPA 的 rollout 数。另加 "GEPA-on-H_serve（不训练）" 作为动机对照。
- 原文关键句："The majority of GEPA's rollout budget is spent on validation, where scores are utilized solely for candidate selection and not for producing learning signals"（§4 Obs.1，p.9）；"GEPA achieves this by extending rewards µ into a feedback function µf that extracts textual traces during evaluation and returns them with the final score as feedback_text"（§3，p.6–7）。

---

## 本组小结

### 对 LAHE 创新性的威胁（按严重程度排序）
1. **GEPA 的实证结论（威胁动机）**：等预算下 prompt 优化比 GRPO 权重训练收益更大（表 1）。如果 GEPA 直接优化 H_serve 的提升超过 LAHE 训练后的 Δ_transfer，"通过训练期 Harness 提升模型"的价值就要另作论证。应对：写清固定 H_serve 的现实理由，并报告 GEPA-on-H_serve 和叠加实验。
2. **L2T（威胁概念新意）**：已形式化"teacher 按 student 学习结果优化训练输入（数据/损失/假设空间）"，状态里也有学生模型特征。LAHE 的新意只能落在三处：动作是交互式反馈干预（生成新数据而非筛选旧数据）；反馈是事前梯度对齐代理而非事后训练结果；有 F2S 合法性转换。
3. **PAIRED/UED（威胁叙事结构）**：训练环境按 student 当前能力设计、在固定迁移环境上零样本评测，与 LAHE 的 H_train→H_serve 叙事同构。区分点：LAHE 改信息通道而不改任务；有监督合法性约束；用 SFT 而非 RL。
4. **ALP-GMM**：威胁低，只选任务分布。

### LAHE 最值得借用的
- GEPA：Adapter、Pareto 采样、预算对齐协议、训练与验证 rollout 分开记账。
- PAIRED：regret 式低成本 baseline（教师成功 − student 成功）；ZPD 原则（选能让 student 自行修复的最弱提示）；"随机编辑应大多合法"的候选空间设计原则。
- ALP：类别级预算分配，以及作为 VALU 事后校准标签（ΔU 排序 vs 训练后实际 LP 的秩相关）。
- L2T：RandTeach 式对照（匹配干预数量和类型分布的随机干预）；有效样本数/更新步数对齐。

### 发现的 LAHE 方法或理论缺陷
1. **一轮内漂移未处理**：ΔU 在 θ_t 处计算，但一轮 SFT 包含多步更新，g_R 会随之变化；L2T 图 3 显示最优教学策略随训练阶段改变。spec 只在轮间重算 g_R。建议缩短每轮 SFT，或报告 ΔU 与真实收益的相关性随训练步数的衰减曲线（spec 表里的 corr(one-step) 与 corr(full SFT) 两列可扩展为多个步数点）。
2. **GEPA 选择机制会放大 ΔU 噪声**：逐实例 Pareto 取最大加上 b = 3 的 minibatch 接受规则，会把 spec §3.6 已分析的内积误差变成假阳性候选。需要修改 GEPA 的接受规则和前沿构造，不能只改 Adapter。
3. **评测器非静止**：GEPA 默认分数矩阵可复用；LAHE 中 θ 每轮变化，旧分数作废，S 和 Pareto 前沿必须每轮重建。
4. **目标退化风险**（PAIRED 的 minimax 对抗教训）：只最大化 ΔU 时，可能偏好接近"给完整答案"的干预（其数据梯度与 g_R 最对齐），F2S 过滤后才发现无效，浪费预算。建议把 F2S 合法率作为 GEPA 的硬约束或第二目标，而不是只在事后过滤。
5. **引用错误**：spec §11 中 PAIRED 和 ALP-GMM 的标题（ALP-GMM 还有年份）与 arXiv 原文不符，需要更正。
