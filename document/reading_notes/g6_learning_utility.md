# g6 学习效用 / 影响分数组精读笔记（对应 LAHE 的 VALU）

阅读范围：NICE、LESS、GradAlign、CROPI、Montessori-Instruct、DITS 六篇，全文含附录。记号约定：下文把 LAHE 的奖励目标梯度记作 g_R，把候选 Harness 产出的 SFT 数据梯度记作 g_H，VALU 分数 U(H) = −g_Rᵀg_H。标"【我的分析】"的内容是笔者推断，不是原文结论。

---

## [ICML 2025] NICE: Data Selection for Instruction Tuning in LLMs with Non-differentiable Evaluation Metric（NICE）
- 基本信息：ICML 2025（PMLR 267）/ 新加坡国立大学、A*STAR I2R、SMART、华盛顿大学 / 代码 https://github.com/JTWang2000/NICE
- 问题与动机：LESS 等方法用验证集 NTP loss 的梯度做影响估计，但长文本生成任务的真实指标（pass@k、LLM judge、奖励模型）与 NTP loss 不一致（Fig.1/Fig.6：loss 最低的 checkpoint 奖励最低）。NICE 把评测指标当奖励、把模型当策略，用策略梯度代替验证 loss 梯度，并且在奖励函数不需要标签时可以只用验证 prompt。
- 方法：
  - 目标梯度 = 验证集上的 MC 策略梯度（REINFORCE，无 baseline，奖励原值）：∇θL_r(z_v;θ) = E_{ŷ~f(·|x_v;θ)}[−∇θ log f(ŷ|x_v;θ)·r(z_v,ŷ)]（§3.1）。
  - 理论式（TracIn 形式）：Inf_NICE(z_i,z_v) = Σ_e η̄_e ⟨∇θL(z_i;θ_e), ∇θL_r(z_v;θ_e)⟩。由于 ∇L_r = −g_R，这个式子逐项就是 Σ_e η̄_e·(−g_Rᵀg_H)，与 VALU 的 U(H) 同形。
  - 实际实现式（App.F）：Inf_NICE(z_i,z_v) = Σ_e η̄_e · cos( E_ŷ[−∇log f(ŷ|x_v;θ_e)·r(z_v,ŷ)], Γ(z_i;θ_e) )，Γ = m/(√v+ε) 是 Adam 更新方向。即训练侧 optimizer-aware（Adam 预条件），验证侧是原始策略梯度；用余弦而不是内积以抑制短序列偏置（沿用 LESS）。
  - 聚合：先在每个验证子任务内取平均，再对子任务取 max（§2.2）。选 top 5%（task-agnostic）或 20%（task-aware）。
  - AMC 变体：用 GPT-4（或 Qwen2.5-3B/7B）生成验证响应，代入 −∇log f(ŷ*|x_v)·r，不做重要性加权（§3.3）。
  - 推广到影响函数：NICE_IF = ∇L_rᵀ H⁻¹ ∇L(z_i)，用 DataInf 近似 Hessian（§3.2, App.E.3）。
- 实验设置：Llama2-7B、Mistral-7B 为主，附录加 Llama2-13B、Llama3-8B；任务 AlpacaEval（LC win rate）、TLDR 与 RLHF（奖励模型打分）、HumanEval（pass@100，单测布尔值做奖励）；训练池 Tulu 四源 27 万条（task-agnostic）或 RLHF/CodeAlpaca（task-aware）；LoRA r=128、α=512，warmup 4 epoch（5%/20% 数据），梯度随机投影到 8192 维，MC 样本 M=20（HumanEval 500），温度 1.2；基线 Random、BM25、DSIR、RDS、LESS、TSDS；SFT 训练，3 个种子。
- 关键结果：
  - Tab.3：Llama2-7B task-agnostic 下 RLHF 奖励 NICE 2.82 / AMC 3.03，LESS 1.44（低于 Random 2.05），Full 2.31；AlpacaEval NICE 27.61±2.13 vs LESS 26.94±2.37；HumanEval pass@100 48.59±2.08 vs 47.50±1.57。Mistral-7B RLHF NICE 3.10 vs LESS 1.70。
  - Tab.10：Llama3-8B RLHF task-agnostic NICE 3.22 vs LESS 1.64。Tab.6：NICE_IF 比 DataInf 全面高（AlpacaEval 20.44 vs 11.11）。
  - Tab.13：用 PPO 梯度代替 MC 策略梯度也优于 LESS。App.I.3：把奖励二值化后 2.25±0.12，低于连续奖励 2.82，仍高于 LESS 和 Random。
  - 成本（Tab.4/5）：训练梯度 48h 与 LESS 相同；验证梯度 NICE 平均 14.67h vs LESS 0.11h（L40）；RLHF（|D_V|=2192）MC 采样 32h + 验证梯度 10h。
- 分数与真实收益的相关性验证：**没有**样本级"分数 vs 真实训练增益"的相关性实验。证据只有最终子集训练后的性能、MC 样本数与性能正相关（Fig.3）、换验证划分后仍优于随机（Fig.5）、高低分样本定性展示（Tab.17/18）。
- 局限：作者承认 MC 采样计算成本不可忽略（§6）；模型太弱时 MC 样本缺乏高奖励响应（§3.3）。我看到的：①RLHF/TLDR 上选数据用的奖励模型就是评测用的奖励模型（App.B.2），收益最大的两项恰好是"选择信号=评测信号"，有奖励模型被利用的风险；②AlpacaEval、HumanEval 上 NICE 相对 LESS 的差距在一个标准差以内；③AMC 用外部模型样本、不做重要性加权，严格说已不是学生策略的 ∇J；④没有 baseline，二值奖励下方差大。
- 与 LAHE 的关系：
  - 覆盖 VALU，重合度**高**。VALU 的打分公式 −g_Rᵀg_H 就是 NICE 的 TracIn-PG 影响分数（NICE 还多了 Adam 预条件和余弦归一化），而且同为"不可微 verifier → 策略梯度 → 与 SFT 数据梯度内积"，同为 LoRA + 随机投影。
  - 剩余差异空间：NICE 给固定数据池打分做选择；VALU 打分的对象是"候选 Harness 生成并经 F2S 转换的监督"，且用 ΔU 评估原子编辑的边际价值；g_R 在 H_serve 下估计、每轮随新模型重算；场景是多轮 agent（AppWorld）而非单轮生成。差异全部在"打什么、为谁打、何时重算"，不在分数本身。
  - 可借用：App.F 的显式公式和代码直接当 VALU 打分器参考实现；"子任务平均后取 max"的聚合方式；二值奖励消融（I.3）提醒二值 verifier 的信号会变弱。
  - baseline：应作为 baseline，形式是"原始 Harness 数据 + NICE 打分选择"（不做 LOHI 干预），等价于规格中的 GEPA-Gradient，建议在论文里明确称为 NICE 并直接复用其公式（含 Adam/cos 版本）。
- 原文关键句："NICE assigns a higher influence score to a training data point zi if its gradient (of the training loss) is more similar to the policy gradients of the validation performance evaluated by the reward function r."（§3.1, p.4）

---

## [2402.04333] LESS: Selecting Influential Data for Targeted Instruction Tuning（LESS）
- 基本信息：ICML 2024（arXiv v3 2024-06-13）/ Princeton PLI、UW / 代码 princeton-nlp/LESS
- 问题与动机：给定少量目标能力的示例，从大规模混合指令数据中选出能培养这一能力的子集。经典 TracIn 影响估计假设 SGD、不处理变长序列、梯度维度太大，不能直接用于 LLM 指令微调。
- 方法：
  - 目标梯度 = 验证集（few-shot 示例）上的 **NTP loss 梯度**，不是奖励。
  - Adam 影响（Def.3.1）：Inf_Adam(z,z') = Σ_{i=1..N} η̄_i · cos(∇ℓ(z';θ_i), Γ(z,θ_i))，Γ = m_{t+1}/(√v_{t+1}+ε)。只有训练样本侧是 Adam 更新方向，验证侧是普通梯度；m、v 取自 warmup 训练的优化器状态。
  - 子任务聚合（Eq.2）：先对每个子任务求平均验证梯度，再算余弦，最后对子任务取 max。
  - 降维：LoRA（r=128、α=512、所有注意力矩阵；Llama-2-7B 可训参数 1.35 亿，占 1.95%）+ Rademacher 随机投影到 d=8192（用 TRAK 的在线实现）。
  - Warmup：在随机 5% 数据上 LoRA 训练 4 epoch，取 N=4 个 checkpoint；梯度数据库可复用于新任务；可用小模型选、给大模型训（LESS-T）。
- 实验设置：训练池 FLAN V2、CoT、Dolly、OASST1 约 27 万条；目标 MMLU（5-shot，285 条验证）、TyDiQA（9 条验证）、BBH（69 条验证）；模型 Llama-2-7B/13B、Mistral-7B，附录 Pythia 14M–12B；基线 Random、BM25、DSIR、RDS；选 5%，SFT（LoRA），3 种子。
- 关键结果：
  - Tab.2：Llama-2-7B 上 LESS 5% 对比 Random 5%：MMLU 50.2 vs 46.5，TyDiQA 56.2 vs 52.7，BBH 41.5 vs 38.9；Mistral-7B 上 5% 子集超过全量（MMLU 61.8 vs 60.4）。
  - Tab.9（optimizer-aware 的价值）：warmup 用全量数据时，SGD 影响平均 49.7、SignGD 47.8、Adam 50.5。差距不大，SGD 公式在 TyDiQA 上还略高（58.1 vs 57.9）。
  - Tab.13（长度偏置）：用未归一化内积时，选出的序列平均长度 11.3/19.7/19.0（随机为 105.4），性能 47.3/52.3/37.4，在 TyDiQA、BBH 上低于随机；余弦版本 50.2/56.2/41.5。Fig.3/4：样本梯度范数和 Adam 更新范数都随补全长度增加而下降。
  - Tab.5/6：不做 warmup、直接用预训练或 Chat 模型梯度，平均 46.2，与随机 46.0 几乎相同；只用 1 个 checkpoint 平均 47.8，4 个为 49.3。
  - Tab.11：投影维度 1024/2048/4096/8192 平均 48.4/48.8/49.2/49.7（单种子）。
  - 成本（Tab.4，A100）：warmup 6h，梯度特征 48h，存储 17.7GB，选择 <1 分钟。
- 分数与真实收益的相关性验证：**没有**。只有选出子集的最终性能；App.I 图 6–8 反而显示验证 loss 下降不一定带来准确率上升；App.J 只画了相似度分布。
- 局限：作者列出四条：必须 warmup；用补全 token 平均梯度代表序列，长文本下含义模糊；最小化 loss 不单调提升准确率；一阶近似假设影响线性可加，重复样本会被双倍计分（§8）。我看到的：Pythia 选的数据迁移到 Llama-2 反而不如随机（Tab.12：48.7 vs 52.7），跨模型迁移不可预测。
- 与 LAHE 的关系：
  - 覆盖 VALU 的 g_H 侧计算和降维工程，重合度**中**。LESS 的目标是 loss 而非 verifier 奖励，所以和 VALU 的 g_R 部分不重合。
  - 剩余差异空间：奖励梯度（NICE 已占）、生成侧干预、H_serve 条件化。LESS 对 LAHE 的价值主要是**方法学警告**，不是创新威胁。
  - 可借用：梯度数据库与投影代码；Tab.13 的长度偏置诊断（直接复用其"报告所选样本平均长度"的做法）；Tab.9 的 SGD/SignGD/Adam 三种公式对照，正好用于 VALU 的 U vs U_opt 消融。
  - baseline：作为"loss 目标"对照：把 g_R 换成 H_serve 下已验证成功轨迹的 SFT loss 梯度，其余不变（GEPA-LESS）。这能回答"verifier 奖励梯度相对 loss 梯度是否必要"。
- 原文关键句："the gradient norm of the sequence ∥∇ℓ(z; θt)∥ is negatively correlated with the length of the completion"（§3.2, p.3）

---

## [2602.21492] GradAlign: Gradient-Aligned Data Selection for LLM Reinforcement Learning（GradAlign）
- 基本信息：arXiv v2 2026-07-18 / 清华 IIIS、CMU LTI（Welleck、Yiming Yang）/ 代码 https://github.com/StigLidu/GradAlign
- 问题与动机：RL 训练题目质量参差（错误标签、分布偏、过易），按准确率接近 50% 等启发式筛选会把"奖励随机"的坏题当成好题。作者用小的可信验证集的策略梯度方向做在线课程。
- 方法：
  - 目标梯度 = 验证题上的 GRPO surrogate 梯度（忽略 clip 和 KL，on-policy）：g_v^i = (1/k_v) Σ_j Â_{i,j} ∇θ log πθ(o_{i,j}|p_i)，G_v = 验证集平均。
  - 候选题同样算 GRPO 梯度 g_{r,i}（k_r 次 rollout），分数 s = cos(g_{r,i}, G_v)，每轮取 top M/q（Alg.1）。候选侧也是 RL 策略梯度，不是 SFT 梯度。
  - 每 U=10 步重新 rollout 验证集、重算 G_v（§4.4），刻意不用离线轨迹 + 重要性采样。
  - 理论：Thm 4.1，无归一化的无偏优势下估计量对期望准确率梯度无偏；Thm 4.2，二值奖励、k≥2 时，组内标准化只改变单题梯度的幅度，期望方向不变：E[ĝ_norm(x)] = c_θ(x)∇p_θ(x)，c_θ(x)≥0（App.C.2 给出 c_θ 的闭式）。App.C.3 给反例：非二值奖励下组内标准化会改变方向。
  - 不是 optimizer-aware（原始梯度余弦，训练用 AdamW lr 1e-6）；文中未见 LoRA 或随机投影，内存分析按存一个候选梯度加聚合验证梯度约 6N 计（App.F），应为全参梯度。
- 实验设置：GRPO，Qwen2.5-72B-Instruct 判二值奖励；模型 Qwen3-8B-Base、Qwen2.5-1.5B-Math(-Instruct)；三种场景：50% 题目奖励替换为 Bernoulli(0.5) 噪声（DAPO 语料）；Countdown 只占 12% 的不平衡混合池；WebInstruct 80.8 万低效用题；基线 Random、AccGreedy（准确率最接近 50%）、LearnAlign（训练集内部梯度对齐，无验证集）。
- 关键结果：
  - Tab.1（噪声奖励）：测试平均 GradAlign 44.4 vs Random 37.2 vs Align 39.1 vs AccGreedy 15.2；选中样本里坏题比例第 0 步 17.8%、第 100 步 29.9%，AccGreedy 81.8%/87.1%。
  - Tab.2（不平衡）：Countdown 测试 34.0 vs Random 10.4 vs Align 28.2。Tab.3（低效用）：测试平均 47.1 vs Random 45.0。
  - Fig.4：余弦优于内积（AMC23 68.2 vs 62.8）；直接在验证集上训练会过拟合验证集、测试变差。Tab.4：验证集 10/30/100 题时测试 32.7/32.1/34.0，都远高于基线。
  - 成本：标准设置下相对无筛选训练增加约 65% 计算（§5.2，App.F 给 FLOP 分解：候选 rollout 2.6e18、候选梯度 7.9e18、验证梯度 3.1e17、RL 更新 1.6e19）。
- 分数与真实收益的相关性验证：没有分数对真实增益的回归。间接证据有两类：坏题识别率（Tab.1、App.B Fig.6，余弦比内积更能分开干净题与坏题）；**分数自身的可重复性**（App.E Tab.6：同一题两次独立采样算出的余弦分数 Pearson 相关，k_v=32/128/512 时为 0.30/0.49/0.79）。主实验多数设置 k_v=16（Tab.5），低于表中最小的 32。
- 局限：作者承认依赖代表性验证集、约 65% 额外开销。我看到的：①k_v=16 时分数的种子间一致性大概率低于 0.30，排序主要靠大规模候选池的统计优势；②理论只保证单题方向，验证集平均 G_v = Σ_i c_θ(x_i)∇p(x_i)/|P_v| 是按 c_θ(x_i) 重新加权的和，不等于 ∇J 的方向【我的分析】；③全部是单轮数学/选择题。
- 与 LAHE 的关系：
  - 覆盖 VALU 的 g_R 估计与"每轮按当前策略重算目标方向"，重合度**中**。它已经做了"奖励梯度对齐 + 随策略演化动态重算"，所以 LAHE 不能把"g_R 每轮重算"当作新意。
  - 剩余差异空间：GradAlign 是 RL→RL 选题，候选侧是策略梯度；VALU 是 RL 目标 → SFT 监督，候选是 Harness 生成并转换的监督，且做的是生成侧干预。
  - 可借用：Thm 4.2 可以直接作为"AppWorld 二值 verifier 下用 GRPO 归一化优势估计 g_R 方向"的理论依据（同时引用 C.3 说明部分得分奖励不适用）；Tab.6 的"两次独立采样的分数 Pearson 相关"是 VALU 必做的可靠性诊断；Scenario 1 的噪声注入实验设计可移植为"注入依赖隐藏信息或错误标签的 Harness 候选，检查 VALU 是否拒绝"。
  - baseline：可作为"不改 Harness、只做 RL 选题"的同预算替代路线（AppWorld 任务池上 GradAlign + GRPO），属于强但非必需的 baseline。
- 原文关键句："group-wise advantage normalization biases the magnitude of the per-problem GRPO gradient but preserves its expected direction"（Thm 4.2, §4.2, p.5）

---

## [2510.26491] Data-Efficient RLVR via Off-Policy Influence Guidance（CROPI）
- 基本信息：arXiv v2 2026-04-15 / 清华 CoAI（黄民烈、王宏宁）、Z.ai / 代码 https://github.com/thu-coai/CROPI
- 问题与动机：RLVR 选题多为启发式；在线影响估计需要为每个候选 rollout，1.5B、8192 长度下一次 rollout 步 319.8s，而一次前向+反向 35.9s（8.91 倍，Tab.8）。全参梯度存储与投影也很贵。
- 方法：
  - 影响定义（Eq.2, App.A）：Inf(πθ; s0, s0') = ⟨∇θJ(θ;s0), ∇θJ(θ;s0')⟩，∇J = E_τ[R(τ)∇log πθ(τ|s0)]，按 SGA 一阶展开推导。目标梯度和候选梯度都来自 verifier 奖励的策略梯度。
  - 离策略梯度（Eq.4/23）：ĝ_β(θ,s0) ≈ (1/K) Σ_k (1/|τ_k|) Σ_t ∇θ ρ_{k,t} Â^β_{k,t}，ρ = πθ/β 为 token 级重要性比，β = π_θ0，轨迹在训练前一次性采好；即去掉 clip、把 π_old 换成 β 的 GRPO 梯度。验证侧与候选侧都用这一估计。
  - 稀疏随机投影：先随机保留一部分梯度维度，再做高斯投影（sparse ratio 实际取 0.01，用 TRAK 实现）；POPI = cossim(P_sparse ĝ_β(s0), P_sparse ĝ_β(D_val))（Eq.6）。投影目标维度未在文中找到。
  - 多验证集用 Reciprocal Rank Fusion：U = Σ_j 1/r_j(s0)（Eq.7）。分阶段课程：每阶段用当前 checkpoint 重新给全训练池打分，取 top 10%，GRPO 训练 E=200 步（Alg.1）。
  - 不是 optimizer-aware（作者在局限里明确只做 SGD 一阶）；全参梯度，不用 LoRA。
- 实验设置：Qwen2.5-1.5B/7B-Instruct、R1-Distill-Qwen-1.5B；训练池 47K 数学题；验证集取各测试集 20%（上限 100 条），报告时排除；基线 Learnability p(1−p)、Pass Rate、一次性全局影响函数、DAPO 动态过滤；VeRL，n=8 rollout，KL 系数 0.001。
- 关键结果：
  - Tab.1：1.5B@1k 步目标任务平均 CROPI 70.26 vs 全量 GRPO 69.42 vs 一次性影响 68.70 vs Pass Rate 69.26；非目标任务 29.60 vs 27.06。7B@600 目标 58.63 vs 57.44。表中未报告方差或多种子。
  - 加速：1.5B 上 2.66 倍步数加速；计入选择时间后仍有 2.16 倍；到 70% 目标准确率的墙钟加速 2.17 倍（§5.2）。Tab.5：保留分阶段流程、改为随机选 10% 时 68.04，低于全量。
  - 成本（Tab.2，8×H100/阶段）：1.5B 选择 1.2h（19k 题）vs 训练 5.2h；7B 2.6h vs 9.6h；1.5B-R1 3.4h vs 13.7h。
  - **投影保序**（§6.1, Fig.4, App.H）：对全参梯度直接随机投影，余弦相似度 top-10% 近邻的保留率只有约 13%，接近随机；sparse ratio 0.1 时接近 80%（3B 模型同样规律）。作者归因于 fp16 数值误差被投影放大。
  - **离策略近似质量**（App.G）：50 道题上离策略与在策略梯度余弦 >0.6 的有 40 道，但 top-10% 排序一致率只有 28.80%。
- 分数与真实收益的相关性验证：没有分数对真实增益的验证；只有上面两项"估计器 vs 精确值"的保真度检验，以及选中题目的语义相似度、通过率、难度随阶段变化（§6.2, App.I）。
- 局限：作者承认只做 SGD 一阶、离策略误差无理论分析、全对/全错题梯度为零、只做单轮数学、fp16 数值误差。我看到的：选中样本多样性下降、训练熵显著低于全量基线（App.I.3, App.J），可能限制后期探索；目标任务平均提升约 1 个点且无方差报告。
- 与 LAHE 的关系：
  - 覆盖 VALU 的 g_R 估计与降维，重合度**中**。和 GradAlign 一样是 RL→RL 选题，不涉及 SFT 监督或生成侧。
  - 剩余差异空间：同 GradAlign。另外 CROPI 证明"复用旧策略轨迹估计目标梯度"保序很差（28.8%），支持 LAHE 规格"g_R 必须用当前 θ、H_serve 新采样"的设计。
  - 可借用：precision@k 保序检验协议（直接用于验证 VALU 的 LoRA 投影是否可用，务必在 fp32 下重测）；稀疏投影技巧；RRF 聚合多个参考任务组的排序（可替代"子任务取 max"）。
  - baseline：不建议作为主 baseline；可做一个消融"g_R 用上一轮 checkpoint 的离策略轨迹估计"，量化省 rollout 的代价。
- 原文关键句："when we directly apply random projection to the full gradient (i.e. sparse ratio equals 1), the precision@10% of similarity ranking is only around 13%, comparable to random selection"（§6.1）；"the off-policy gradient estimator achieves only 28.80% consistency"（App.G）

---

## [2410.14208] Montessori-Instruct: Generate Influential Training Data Tailored for Student Learning（Montessori-Instruct）
- 基本信息：arXiv v1 2024-10-18 / 清华软件学院、CMU LTI（Chenyan Xiong）/ 代码 https://github.com/cxcscmu/Montessori-Instruct
- 问题与动机：合成数据有噪声、信息量低、格式单一。已有方法要么用 LLM judge 过滤，要么提示教师"出更难的题"（LLM2LLM），都没有直接按"对学生训练有没有用"来优化**生成器本身**。
- 方法：
  - 局部数据影响（Eq.1，沿用 MATES）：I_m(x_i; D_ref) ≈ −L(D_ref | A(y_i|x_i; m)) + L(D_ref | m)。A 是用 Adam 在单条 (x_i,y_i) 上**真实训练一步**；L 是学生在参考集 D_ref（Alpaca GPT-4）上的 SFT loss。不用梯度内积，直接测"训一步后参考 loss 降了多少"。App.B 从影响函数推到这一形式（ε=1/n 时 θ 变化 ≈ n⁻¹H⁻¹∇L）。
  - 偏好构造（Eq.3）：同一 seed prompt p 下，影响为正和为负的两条**指令**组成 (p, x+, x−)。
  - 生成器优化（Eq.4）：用 DPO 训练教师 M（β=0.1，lr 1e-6），让教师更倾向生成高影响指令。更新后的教师重新合成 10K 数据从头训练学生。
  - 迭代：下一轮用上一轮更新后的学生重新测影响，再更新教师（每轮 probing 2K）。
- 实验设置：教师 Llama3-8B-Instruct；学生 Llama3-8B、TinyLlama-1.1B（全参 SFT，FSDP，1 epoch）；seed 池 Alpaca GPT-4 52K；先用 1K 数据 warmup 学生；probing 10K、偏好对 6,792；评测 Alpaca Eval 2.0（对 Self-Instruct 训练的学生做 head-to-head）、MT-Bench 及 MMLU/GPQA/ARC-C/GSM8K/HellaSwag；基线 Self-Instruct、GPT-4o 当教师、Self-Reward（GPT-4o 外部评委）、LLM2LLM。
- 关键结果：
  - Tab.1（8B 学生）：LC-WR 第 1/2 轮 54.92%/56.82%（Self-Instruct 为 50%，GPT-4o 教师 54.95%），MT-Bench 6.903/7.092（Self-Instruct 6.490，GPT-4o 教师 5.918）。摘要中的相对提升为 18.35%（Alpaca Eval）与 46.24%（MT-Bench）。
  - Tab.2 消融：打分方式 LLM-as-Judge 53.42%、训练 loss 52.34%、局部影响 54.92%（LC-WR）；只用高影响数据做 bootstrap（不训教师）50.59%，优化响应 51.59%，优化指令 54.92%；直接用测试集做 seed 时 57.64%（泄漏上界）。
  - Fig.5：为 1.1B 学生优化的教师生成的数据，换给 Llama3-8B、Qwen1.5-7B、Mistral-7B、Gemma2-9B 都优于 Self-Instruct。Fig.4：三轮迭代对 Self-Instruct 胜率 40.2→46.4→51.9。
  - 成本（Tab.7）：8B 学生每条数据测影响 13.4s（读 checkpoint 2.69s + 训一步 4.12s + 参考集评估 4.19s）；最终每条数据 5.842s vs Self-Instruct 0.486s；8×H100。
- 分数与真实收益的相关性验证：局部影响本身就是"一步训练后的真实参考 loss 变化"，作为一步增益它是测量值而非近似。但"一步 loss 增益 → 最终任务表现"之间没有样本级相关系数；只有 Fig.3a/b 显示教师 DPO margin 增大时学生 Alpaca Eval、MT-Bench 同向上升（未报告系数），Fig.3c 显示更新后教师的数据影响分布右移。
- 局限：作者承认只做到 10K 规模、额外开销（§6）。我看到的：①目标是参考集 SFT loss，不是任务指标或奖励；②优化后教师生成的指令明显变长（App.C, Fig.11/12），"更长更复杂"可能部分来自 loss 型分数的长度偏好，未做长度控制；③单条样本一步 Adam 更新如何设置优化器状态未在文中找到（若从零状态开始，一步 Adam 接近 SignGD【我的分析】）；④只有单轮指令数据。
- 是否作用于"生成数据的机制"：**是**。这是本组唯一一篇真正用影响信号去优化生成器参数的工作（Tab.2 中"训教师"明确优于"只挑数据再 bootstrap"），而且随学生更新迭代。
- 与 LAHE 的关系：
  - 覆盖 VALU + 协同进化循环，重合度**高**（就"用学生的学习效用去优化数据生成器，并随学生演化重测"这一主张而言）。LAHE 把生成器换成 Harness，但"学习效用驱动生成器、而非执行成功或 judge 质量"的论点 Montessori 已经提出并验证。
  - 剩余差异空间：①生成器是可离散编辑的训练期 Harness 程序（反馈粒度、错误恢复委托、观察呈现），而不是教师权重；②效用目标是 H_serve 下 verifier 奖励的梯度，而不是参考集 loss；③多轮 agent、真实环境验证；④训练期 Harness 与部署 Harness 不同，需要 F2S 剔除依赖隐藏信息的样本——Montessori 没有训练/部署不一致问题；⑤ΔU 是对单个原子编辑的边际评估，Montessori 是对单条样本。
  - 可借用：①"一步真实训练 + 参考集评估"可作为 VALU 一阶近似的 **oracle**，用来回答 RQ2（U 与真实一步增益的排序相关）；②"同一 seed 下正负影响成对"的配对构造，与 ΔU 的配对重放思路一致，可直接用来训练 Harness 提案器（如用 DPO 训练 Meta-Agent 偏好高 ΔU 的编辑）；③"只挑数据 vs 优化生成器"的消融设计（Tab.2 红行）可平移为"VALU 只选样本 vs VALU 指导 Harness 编辑"。
  - baseline：应作为 baseline。实现为 Montessori-Harness：GEPA 提出的候选 Harness 生成监督后，对每条监督做一步 LoRA 训练，在 H_serve 下成功参考轨迹上测 loss 下降，按此排序或选编辑。它同时检验"奖励梯度 vs 参考 loss"和"梯度内积 vs 真实一步更新"两个变量。
- 原文关键句："we utilize local data influence of synthetic training data points on students to characterize students' learning preferences. Then, we train the teacher model with Direct Preference Optimization (DPO) to generate synthetic data tailored toward student learning preferences."（Abstract）

---

## [2502.00955] Efficient Multi-Agent System Training with Data Influence-Oriented Tree Search（DITS）
- 基本信息：arXiv v2 2026-04-24 / 中科大（何向南、冯福利）、CMU（Chenyan Xiong）/ 代码 https://github.com/swt-user/DITS
- 问题与动机：多智能体系统（MAS）自训练常用 MCTS 合成数据、按 Q 值构造 DPO 偏好对（Optima）。但 Q 值衡量"这一步能否答对"，不衡量"这条数据对训练有没有用"。Fig.1a/Fig.3 显示 Q 值与影响分数差异很大。
- 方法：
  - MCTS 合成（§2.1，沿用 Optima）：按 Q 值 softmax 选节点（Eq.2），每次扩展 d=3 个动作、重复 k=8 次，Q = 包含该节点的轨迹平均奖励；同状态下 Q 最高与最低的动作构成偏好对 z=(s, a_h, a_l)。
  - 影响分数（Eq.9–13）：目标是验证集上的**不可微指标** F_val（F1 / EM / LLM 判对）。用 DPO 训练 loss 的梯度做一步 LoRA 梯度下降，再在验证集上推理，用有限差分近似：IF_val(z_i) ≈ (1/ε)[F_val(θ* − ηε∇θL_tr(z_i,θ*)) − F_val(θ*)]。不需要验证侧梯度，只需推理。
  - 选择分数（Eq.14）：H(z_i) = IF_val(z_i) + γ·Q(s, a_h)，取 top α（α=0.5，γ=1）；迭代：每轮用上一轮模型合成数据，再从初始模型重训（Alg.1）。
  - 不是 optimizer-aware（一步普通梯度下降）；LoRA，无随机投影。ε、η 的取值未在文中找到；在 20 条验证集上，离散指标如何对极小扰动给出非零差分，文中也未说明。
- 实验设置：Information Exchange（HotpotQA、2WMH QA、TriviaQA、CBT）、Debate（ARC-C、MMLU）用 Llama-3-8B-Instruct；DeepSearch（WebWalker，WebThinker 三智能体，Serper 搜索）用 QwQ-32B；验证集 20 条；基线 CoT、MAD、AutoForm、Optima 三变体。
- 关键结果：
  - Tab.1：DITS-iSFT-DPO 在全部 6 个数据集上最高，如 2WMH QA 76.0 vs Optima-iSFT-DPO 74.2。Tab.2：WebWalker 47.2 vs Optima-DPO 46.6。
  - Tab.3（单轮）：2WMH QA 上 Q 值选择 61.1、随机 60.6、DITS(γ=0) 62.2；MMLU 上 γ=1 最好（52.3）。
  - **执行价值与学习价值的分离**（App.G.2）：Q 值与影响分数相关系数约 0.1；Tab.6 中"高 Q、低影响"子集 59.8，低于随机 60.6，"低 Q、高影响"61.7 最高（V=20）。§2.2：DPO loss 与验证指标的相关性 <0.2。
  - 分数稳定性（App.G.3）：20 条与 200 条验证集算出的影响分数 Pearson 0.912；5 个不同 20 条验证集训练结果 61.8–62.4（Tab.7）。
  - 成本：Tab.4（2WMH QA）DITS 总计 106 GPU 小时得 F1 0.612，Optima 98h/0.607、195h/0.610；Tab.5 估计每条数据影响计算 0.7e15 FLOPs，TRAK 4.6e15，LESS 18e15（S=2000、V=20、8B、d=8192 假设下）。
- 分数与真实收益的相关性验证：没有样本级"分数 vs 真实训练增益"回归。最接近的是 Tab.6 的子集对照（按分数分组后真实训练），以及分数跨验证集的一致性 0.912。
- 局限：作者承认未覆盖动态生成智能体等开放协作，估计器对实时场景太贵。我看到的：①标题与摘要说影响分数"引导树搜索"，但正文 MCTS 的节点选择只用 Q 值（Eq.2），影响分数只出现在搜索结束后的筛选（Alg.1 第 8–11 行）；按文本描述，影响没有改变生成过程本身，生成侧的改进来自"迭代重训后的模型再合成"；②有限差分细节缺失；③增益幅度小（多数 1–2 个点），表中无方差。
- 是否作用于"生成数据的机制"：**部分**。数据由 MCTS 生成后按影响选择；"把合成预算从 Q 值 rollout 挪到影响估计"（§4.3, Fig.1b）是预算分配层面的结论，不是用影响去改生成策略。
- 与 LAHE 的关系：
  - 覆盖 VALU + 预算公平对照，重合度**中-高**。①它在 agent/多智能体、带工具（DeepSearch）的场景里，已经用"非可微指标 + 一步更新"估计了合成数据的学习价值；②它已经提出并用数据支持了 LAHE 的核心动机——"执行价值高 ≠ 学习价值高"（相关约 0.1，高 Q 低影响劣于随机）。
  - 剩余差异空间：①DITS 对固定生成流程的产物做筛选，LAHE 修改训练期 Harness（反馈、恢复委托、观察）去改变学生自己会产生什么动作；②DITS 没有训练/部署 Harness 差异与 F2S；③DITS 用有限差分（每个候选都要在验证集上重新推理），VALU 的 g_R 每轮只估计一次、所有候选共享，候选侧只需一次反向——在候选数远大于验证集推理成本时 VALU 更省，这是 VALU 相对 DITS 唯一站得住的效率论点【我的分析】；④AppWorld 是稀疏二值多步奖励，一步极小更新后的有限差分大概率全为零，DITS 式估计在 LAHE 场景未必可行，但需要实验证明，不能假设。
  - 可借用：Tab.6 的"四象限"设计（高/低执行通过率 × 高/低 VALU）直接用于检验 H1；"同等合成预算下把预算给影响估计还是给更多 rollout"的对照（Tab.4、Fig.1b）可用于 RQ3 的预算公平比较。
  - baseline：应作为 baseline（DITS-style VALU）：对候选 Harness 产生的监督做一步 LoRA 更新，在 H_serve 下的参考任务上 rollout 测成功率变化，与梯度内积版 VALU 同预算比较。
- 原文关键句："Our experiments reveal a weak correlation (less than 0.2) between the DPO loss and performance metrics F such as F1-score or Accuracy on the validation set."（§2.2）；"Data points with high Q-values but low influence scores ... significantly degrade model performance, performing even worse than random select."（App.G.2）

---

## 本组小结

### 核查项总表

| 论文 | 分数公式（实际实现） | 目标信号来源 | optimizer-aware | 降维 | 分数↔真实收益验证 | 计算成本（原文） | 作用于生成机制 |
|---|---|---|---|---|---|---|---|
| NICE | Σ_e η̄_e·cos(E[−∇log f(ŷ)·r], Γ_Adam(z_i)) | 验证集 MC 策略梯度，奖励=RM/judge/单测，无 baseline | 训练侧是（Adam Γ） | LoRA r128 + 投影 8192 | 无；仅最终性能 | 验证梯度均值 14.67h vs LESS 0.11h；训练梯度 48h | 否，选择 |
| LESS | Σ_i η̄_i·cos(∇ℓ(z'), Γ_Adam(z)) | 验证集 NTP loss | 训练侧是 | LoRA r128 + Rademacher 8192 | 无；附录显示 loss↔准确率不一致 | warmup 6h + 特征 48h（A100），17.7GB | 否，选择 |
| GradAlign | cos(g_GRPO(候选), 平均 g_GRPO(验证)) | 验证集 GRPO 梯度，二值 judge 奖励，每 10 步重算 | 否 | 未在文中找到（按全参） | 无；分数可重复性 Pearson 0.30/0.49/0.79（k=32/128/512） | 相对训练 +65% | 否，在线选题 |
| CROPI | cos(P_sparse ĝ_β(候选), P_sparse ĝ_β(验证))，多验证集 RRF | 离策略 GRPO 梯度（β=π_θ0，token 级 IS） | 否（作者自认只做 SGD） | 全参 + 稀疏随机投影，sparse ratio 0.01 | 无；离策略 vs 在策略 top-10% 保序 28.8%；普通投影保序约 13% | 选择 1.2–3.4h vs 训练 5.2–13.7h/阶段（8×H100） | 否，分阶段选题 |
| Montessori | −L(D_ref; 训一步后) + L(D_ref; 当前) | 参考集 SFT loss（Alpaca GPT-4） | 是（真实一步 Adam） | 无（真实训练，全参） | 分数本身即一步真实增益；教师 margin 与学生表现同向（无系数） | 8B 每条 13.4s，8×H100 | **是**，DPO 训练教师 |
| DITS | (1/ε)[F_val(θ−ηε∇L_DPO(z)) − F_val(θ)] + γQ | 验证集不可微指标（F1/EM/judge），20 条 | 否（一步 GD） | LoRA，无投影 | 无回归；四象限子集对照；20 vs 200 验证集 Pearson 0.912 | 每条 0.7e15 FLOPs；总 106 GPU h | 部分，按正文仍是生成后筛选 |

### 对 LAHE 创新性的威胁（按严重程度）
1. **NICE 使 VALU 的打分公式本身没有新意。** U(H) = −g_Rᵀg_H 逐项等于 NICE 的 TracIn-PG 影响（§3.1），NICE 还多了 Adam 预条件和余弦。LAHE 规格已承认"用奖励梯度挑数据"不新，但"VALU"这个组件名容易被审稿人读成新打分方法。论文里应把 VALU 写成"NICE 式分数在 Harness 编辑空间上的使用方式"，新意只放在 ΔU 的配对边际评估、H_serve 条件化和 F2S 之后打分。
2. **Montessori-Instruct 已经做了"用学生学习效用优化数据生成器，并随学生迭代"。** 而且有"优化生成器优于只挑数据"的消融（Tab.2），以及跨学生迁移（Fig.5）。LAHE 的"按学习需求进化生成器"在概念上被占，剩余差异必须落到：生成器是离散训练期 Harness；目标是部署 Harness 下的 verifier 奖励；训练/部署信息不一致带来的 F2S 合法性问题；多轮 agent。
3. **DITS 已在多智能体/搜索 agent 场景提出并实证"执行价值 ≠ 学习价值"。** Q 值与影响相关约 0.1，高 Q 低影响子集劣于随机（App.G.2）。这正是 LAHE H1 的动机句，必须引用并说明 LAHE 的区别在"改 Harness 让学生产生新动作"而非"筛已有轨迹"。DITS 的有限差分法还给了一个不需要 g_R 的竞争方案。
4. **GradAlign、CROPI 已做"奖励梯度对齐 + 随策略演化重算"。** LAHE 不能把"g_R 每轮重算"列为贡献；它们是 RL→RL 选题，与 LAHE 的 RL 目标→SFT 监督→生成侧干预不同。
5. LESS 不构成新意威胁，但其负面结果（长度偏置、warmup 必要性）直接约束 VALU 的设计。

### 最值得借用
- 打分实现：NICE App.F 公式与代码（含 Adam Γ 与余弦），LESS 的梯度数据库与投影代码。
- RQ2 的"真值"：用 Montessori 的"一步真实训练 + 参考评估"或 DITS 的"一步更新 + 推理差分"作为一步增益 oracle，计算 VALU 与 oracle 的 Spearman 相关。本组没有一篇做过分数与真实收益的样本级相关验证，LAHE 若认真做 RQ2，这本身是可发表的实证贡献。
- 可靠性诊断：GradAlign Tab.6 的"独立两次采样的分数 Pearson"、CROPI 的 precision@10% 投影保序检验、DITS 的"20 vs 200 参考集分数相关"。
- 实验设计：GradAlign 的噪声注入（注入依赖隐藏信息或错误标签的 Harness 候选，看 VALU 能否压低其比例）；DITS Tab.6 的执行通过率 × VALU 四象限；Montessori Tab.2 的"只选数据 vs 优化生成器"；DITS Tab.4 的同预算成本账。
- 理论依据：GradAlign Thm 4.2（二值奖励下组内标准化保持单题方向）及 C.3 反例。

### 发现的 LAHE / VALU 方法与理论缺陷
1. **长度偏置会污染 U 和 ΔU。** VALU 主分数是原始内积，规格 §3.3 又按 T_j 做逐样本长度归一化。LESS 正是对补全 token 取平均的 loss，结果样本梯度范数和 Adam 更新范数都随长度下降（Fig.3/4），内积版选出的样本平均长度只有 11–20 token，性能低于随机（Tab.13）。所以长度归一化不能消除偏置，反而是偏置来源。LOHI 的某些干预（如"完整答案"反馈）可能让目标动作变短，从而只靠 ‖g_H‖ 变大就得到更高 ΔU。建议：主排序用余弦或固定 ‖g_H‖ 的方向导数，原始内积作为辅助；每轮报告候选监督的平均 token 长度；加 token-weighted 消融（规格已提，应升为必做）。GradAlign Fig.4 也显示余弦优于内积。
2. **g_R 估计噪声可能压过 ΔU 的信号。** GradAlign 单轮数学题上，k=32 时分数两次独立估计的 Pearson 只有 0.30，k=512 才到 0.79（App.E）。AppWorld 是 15–20 轮、稀疏二值奖励，方差只会更大；ΔU 是两个带噪 U 的差，相对噪声更大。规格 §3.6 的 bootstrap 方向正确，但需要事先做"g_R 两次独立估计的余弦"和"U 的种子间一致性"的预实验，以此定 rollout 预算，否则 RQ3 的同预算比较无法成立。
3. **GRPO 归一化优势估计 g_R 时，聚合方向不等于 ∇J。** Thm 4.2 只保证单题期望方向，比例系数 c_θ(x) 随该题通过率 p 变化。参考集上求和得到 Σ_x c_θ(x)∇p(x)，等价于按 c_θ(x) 重新加权各任务【我的分析】。规格 §3.2 第 5 条已提示要称为"与 RL 优化器更新对齐"，这里补充具体机制。另外 AppWorld 若使用部分测试通过率作为奖励（非二值），C.3 反例说明单题方向也不保证。
4. **新初始化的 LoRA 与无 warmup 的风险。** LESS 不做 warmup 时平均 46.2，与随机 46.0 无差别（Tab.5，该实验用的是全参 SGD 影响，不完全同构）；只用 1 个 checkpoint 也明显变差（Tab.6）。VALU 若每轮在当前 θ_t 上挂新 LoRA 再求梯度，标准 LoRA 初始化下 B=0，A 的梯度为零，分数只来自 B 的子空间。建议在固定的、已短暂 warmup 的 LoRA 坐标系里算 g_R 和 g_H，并把 warmup 数据与候选数据隔离。
5. **optimizer 不一致的影响可能不大，但需要状态。** LESS Tab.9 中 Adam 公式相对 SGD 公式只高 0.8 个点（50.5 vs 49.7），SignGD 反而更差。U_opt 需要真实的 Adam 状态（来自 warmup 或上一轮训练），从零状态推出的一步 Adam 方向接近 SignGD。建议 U_opt 继续保持为消融，不必升为主方法。
6. **随机投影要实测保序。** CROPI 在 fp16 全参梯度上直接投影，top-10% 近邻保留率约 13%；LESS 在 LoRA 梯度上投影到 8192 维可用（Tab.11）。VALU 若投影，应先用 CROPI 的 precision@k 协议在 fp32 下对比投影前后的 U 排序，再决定维度与是否稀疏化。
7. **离策略复用不可取。** CROPI 的离策略梯度 top-10% 保序只有 28.8%（App.G）。这支持规格"g_R 用当前 θ、H_serve 新采样"的要求。NICE AMC 用更强模型的样本、不加重要性权重代入策略梯度，也说明用训练期 Harness 下的轨迹估 g_R 会有偏；g_R 必须只来自 H_serve 下的学生 rollout。
8. **多样性塌缩。** CROPI 选中样本语义多样性下降、训练熵低于全量（App.I.3/J）；DITS 影响分布随迭代集中（Fig.4b）；LESS 指出一阶近似把重复样本双倍计分。VALU 驱动的 Harness 搜索可能收敛到少数相似干预，需要在选择环节加多样性或配额约束，并在 RQ 里报告。
9. **"选择信号 = 评测信号"的风险。** NICE 收益最大的 RLHF/TLDR 任务上，选数据用的奖励模型就是评测奖励模型。LAHE 的 g_R 参考任务与最终 H_serve 评测任务必须分组隔离（规格 §3.2 第 6 条已有），并且最终评测最好包含 verifier 之外的指标，防止对 verifier 的漏洞做优化。

