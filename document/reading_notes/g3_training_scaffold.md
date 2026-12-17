# g3 训练期 Harness / 脚手架：服务学习与撤除后保留（精读笔记）

- 阅读日期：2026-11-05。6 篇均读完正文与附录（文本 `/home/work/rsi/paper/_txt/`）。
- 本组重点核查三件事：(1) 是否用学习信号（梯度、优势、似然）选择/修改 harness 或脚手架；(2) 是否在撤除支架或固定部署 harness 下评测；(3) 是否在同一失败状态上比较不同干预。

## 三项核查速览

| 论文 | (1) 用学习信号选/改？ | (2) 撤除/固定部署 harness 评测？ | (3) 同一失败状态比较不同干预？ |
|---|---|---|---|
| HAT | 否。课程顺序固定 H4→H3→H2→H1；35B 只用验证 loss 选 checkpoint | 是。每个 checkpoint × 4 个部署 harness 全矩阵 | 否。附录 F 在同一参考状态上只变输入提示，是 teacher-forced 评测，不是干预 |
| HarnessBandit | 是（只选不改）。优势绝对值均值 + 梯度 sketch 余弦 | 部分。OpenClaw（训练内 harness）+ ClawEval 原生循环（训练外）；没有"撤除"设计 | 否 |
| PATS | 否。用任务类型成功率 EMA 阈值决定编辑模式，refiner 改文本 | 是。部署时去掉整个 scaffold | 部分。固定策略重放同一批任务，比较无/静态/最新 scaffold（任务级，不是失败状态级） |
| SkillScaffold | 是（选 + 改）。似然比效用选择/弃权；效用作 Generator 的 GRPO 奖励 | 是。skill-free 推理 | 部分。M 个候选在同一组固定 Scout 轨迹上打分，不从失败状态重放 |
| CHART | 否。按行为频率 PR% 是否落在 [0.40,0.80] 选 harness | 是。12 个未训练、无提示的 held-out harness + OOD 任务 | 否 |
| Multi-Harness RL | 不选 harness，只比较 GRPO 归一化分组 | 是。训练外 weak-ReAct harness | 否 |

没有一篇用"固定部署 harness 下的奖励梯度 × 候选 SFT 数据梯度"打分，也没有一篇在同一失败状态上受控比较多种干预。

## [2610.01235] Harness Annealing: Learning to Act with Less External Control（HAT）
- 基本信息：2026-10-01；上海交通大学、UC Berkeley；文中未给出 HAT 自身代码链接（harness 基于 HarnessX：github.com/Darwin-Agent/HarnessX）。
- 问题与动机：完整 harness 下的成功轨迹里，"继续找证据"可能只是对 verifier 拒绝的响应。用这些轨迹 SFT，模型学到的是跟随 harness，撤掉 harness 后不会自己做控制决策。作者把"承担指定控制职责、撤除对应支持后仍保持任务性能"定义为 harness internalization。
- 方法：
  1. 四级嵌套 harness H1⊂H2⊂H3⊂H4：H1 只有工具；H2 加状态（近期历史、进度账本、重复动作检测）；H3 加工作流（Locate→Read→Connect→Answer）；H4 加验证（启发式草稿检查，最多 2 次关键词修复搜索，不看参考答案）（表 1、表 7）。
  2. 依赖度指标：HGap(πθ,i,j)=S(πθ,Hi)−S(πθ,Hj)；Δ(πθ)=max_j S(πθ,Hj)−min_j S(πθ,Hj)（式 3–4）。作者要求同时看 S(πθ,H1)，因为处处都差的策略 Δ 也小。
  3. Layered 监督：在决策边界把轨迹改写为 OBS/THINK/ACT 三元组，THINK 放控制判断（由确定性规则从记录构造，无额外模型调用），损失覆盖 THINK+ACT：L = −E_x Σ_{t∈J(x)} log πθ(Think_t, Act_t | Obs_t)（式 6）。对照组 Direct 是整条轨迹序列化 SFT。
  4. 退火课程：θ0 →(D4) H4-trained →(D3) H3-targeted →(D2) H2-targeted →(D1) H1-targeted（式 7）。每阶段混合当前源数据、更强源 replay 和 cue dropout（表 5，例如 9B H2-targeted 为当前 60% + dropout 10% + D3 20% + D4 10%）。
  5. Cue dropout：从 H3 记录里删去工作流指令和工作流观察，形成 H2 风格输入，保留原响应标签；H2→H1 同理。它不是新的低级 harness rollout（附录 B.2）。
- 实验设置：SWE-QA-Pro train 464 题 × 4 harness × 3 轮，GPT-5.5 作教师，过滤后 5,007 条轨迹；评测 SWE-QA（720 题）与 SWE-QA-Pro test（260 题）；Qwen3.5-9B、Qwen3.5-35B-A3B；LoRA r=64，每阶段 1 epoch，9B 三阶段 111/129/144 次更新；GPT-5.5 参考答案裁判（5 维 × 1–20 分）；单种子；无新学生 rollout。
- 关键结果：
  - 9B：H2-targeted 在 H1 下 SWE-QA 71.99→77.00（+5.01），Pro 74.64→77.73（+3.09）；Δ 从 5.48/3.61 降到 0.57/1.32（表 3）。
  - 35B：H1 下只提升 +0.40/+1.36；35B 跨基准、跨 harness 均值最高的是 H4-trained（81.59），不是退火 checkpoint（81.39）（§4.2）。
  - Direct SFT 在 H1 下崩溃：9B SWE-QA 四个 Direct checkpoint 为 16.51–32.45，低于 Base 59.93；Layered 为 53.73–72.48。连 H1 源数据的 Direct 也只有 32.45，说明问题不只是源/部署 harness 不匹配（表 4）。
  - 行为探针：H1 输入下 stop/continue macro-F1 从 64.43 升到 87.79；代价是 H4 输入下从 95.71 降到 93.95（表 9）。
  - τ³-Bench banking 零样本：9B 从 5/97 到最多 8/97（图 3），作者承认训练预算不匹配。
- 局限：作者承认单种子、单一 harness 层级；后续阶段训练量更多、混合不同，没有等预算对照，不能把收益归于退火顺序，也分不开 replay 与 cue dropout 的贡献；Direct/Layered 的监督 token 数和更新次数不匹配（附录 A）。我看到的：教师是 GPT-5.5，没有学生自身的失败状态；课程顺序和混合比例手工设定，9B 和 35B 用不同比例；裁判只看最终答案，不查证据扎根；红格（撤除目标层的评测）同时改变 checkpoint 和部署 harness，作者也说不能隔离单阶段贡献。
- 与 LAHE 的关系：
  - 覆盖组件：H_serve 迁移评测，重合度高。checkpoint × 部署 harness 全矩阵与 HGap/Δ 就是 Δ_transfer 的多 harness 版本。F2S 转换，重合度中。cue dropout"删掉训练期支持、保留动作标签"与 F2S 方向相同，Layered 监督把 harness 提供的决策变成模型输出目标。VALU 无重合。LOHI 低，harness 只做整层增删，不在失败状态上改反馈粒度或恢复委托。
  - 差异空间：(a) HAT 不用学习信号决定撤哪层、何时撤，顺序是预设的；LAHE 的 ΔU 按当前学生的 g_R 选原子编辑。(b) HAT 的数据来自强教师；LAHE 的 LOHI 让学生在自己的失败状态上产出经验证的动作。(c) cue dropout 不检查删掉提示后标签是否还能由部署可得信息推出，作者也承认历史消息里残留了 harness 影响（附录 F.1）。LAHE F2S 的"剔除依赖隐藏信息的样本"在这里是空白。
  - 可借用：全矩阵 + HGap/Δ + Worst 列的报告格式；附录 F 的 teacher-forced 配对探针（固定参考状态，只变输入提示，测 stop/continue F1、末段决策准确率、下一工具准确率），可直接作为 LAHE"撤掉反馈后动作是否保持"的低成本诊断；Direct vs Layered 对照。
  - 是否作 baseline：应作为 F2S 的对照。实现：在 LAHE 同一批干预后轨迹上做三臂，(i) Direct：带训练期反馈的整条轨迹 SFT；(ii) HAT 式：删掉反馈块、保留动作标签、不做合法性过滤；(iii) LAHE F2S。三臂监督 token 数对齐。
- 原文关键句："Successful execution under the full harness is therefore insufficient to establish internalization."（§1，p.2）

## [2609.13739] HarnessBandit: Joint Learnability–Transferability Scheduling for Multi-Harness Agentic RL（HarnessBandit）
- 基本信息：2026-09-12；哈尔滨工业大学、阿里云；文中未给代码链接（训练基于 Polar + slime/Megatron）。
- 问题与动机：同一 ClawGym 任务可以在 OpenClaw、Codex、Gemini CLI 等 harness 下执行。多 harness 训练需要决定每一步用哪个 harness。静态混合回应不了两个问题：这个 batch 有没有学习信号（GRPO 组内奖励全同时优势≈0）；这次更新对其他 harness 是否也有用。
- 方法（重点是精确定义）：
  1. 形式化为非平稳多臂老虎机，臂 = 训练 harness，每个优化步选 1 个。batch 是 harness-pure 的：所有 prompt 来自同一 harness 的任务池，每个 harness 有一份独立打乱的同一任务集，因此 harness 身份不和任务难度混淆，梯度可归属到单臂（§4.1）。
  2. Learnability（式 2、4）：L_h(θ)=E[|A| | h,θ]。实现：每条轨迹取 token-mask 后 |A_{i,t}| 的均值 |A|_τ，同一 prompt 组内平均，再对该 harness 的所有组平均：L_{h_t} = (1/|G_{h_t}|) Σ_g (1/|T_g|) Σ_{τ∈T_g} |A|_τ。组等权，防止长轨迹主导。优势用 Dr.GRPO（留一基线，不除组内标准差）。
  3. Transferability（式 3、5）：T_{h_t} = (1/|J|) Σ_{j∈J} cos(ĝ_{h_t}, EMA_j)，J 是除当前臂外已有 EMA 的 harness。ĝ_{h_t} 是本步 batch 梯度（所有 microbatch 反向传播之后、优化器使用之前）的 sketch；EMA_j 是 harness j 历次单位 sketch 的指数滑动平均（η=0.3），存在 CPU。首次访问时 J 为空，只看 L。
  4. Gradient sketch 计算（§4.3）：只取最后 K=4 个 transformer block 的参数；排除 embedding 和输出头，理由是它们的梯度主要反映 token 频率，即采样了哪些任务。这些张量约 10^8 个坐标，用一次固定的随机坐标子采样降到 d=65,536 维，每个张量分到的坐标数与其 numel 成比例，使各张量对 ‖ĝ‖² 的贡献按同一常数缩放，余弦不受层形状偏置。各 DP/CP rank 的 sketch 求和后重新归一化。作者引 JL 引理说明线性 sketch 近似保内积。
  5. 归一化、融合、采样（式 6–8）：L 和 T 各自在最近 W=32 个原始观测（跨 harness 合并成一个窗口）上做 min–max 并裁剪到 [0,1]，作者说分臂窗口会抹掉臂间差异；S_h = α·L̃_h + (1−α)·T̃_h，α=0.5；Q_h ← (1−β)Q_h + βS_h，β=0.3；U_h = Q_h + c/√(n_h+1)，c=0.2；p_h = (1−ε)·softmax(U/τ)_h + ε/H，τ=0.3，ε=0.15；前 30 步轮询预热（算法 1）。额外开销是 d 维 gather、一次 all-reduce 和 O(Hd) 次余弦。
  6. 时序：L 和 T 都在该步 rollout 和反向传播之后才观测，用于更新"下一步选谁"的臂值。它不对候选做事前评估。
- 与 LAHE 的 U(H) = −g_Rᵀ g_H 的异同：
  - 相同点：都用参数梯度方向的对齐判断"在这个 harness 上训练，对别的目标有没有用"；都要处理大模型梯度存储（HB 用坐标 sketch，LAHE spec 计划在 LoRA 坐标中逐张量累加）。
  - 不同 1，参照方向：HB 的参照是其他训练 harness 的历史梯度 EMA，衡量训练分布内部的一致性；LAHE 的 g_R 是固定 H_serve 下、独立参考任务上的验证奖励梯度，参照是部署目标。HB 的信号里没有部署 harness。
  - 不同 2，度量：HB 用余弦，去掉了幅度；LAHE 用内积，含 ‖g_H‖（spec §3.3 要求同时报告 cos 与范数）。
  - 不同 3，梯度来源：HB 的 g_h 是同一 GRPO 目标在不同 harness 上的策略梯度；LAHE 是"候选 harness 产生的 SFT 数据梯度"对"RL 奖励梯度"，两个不同目标之间的对齐。
  - 不同 4，时机与动作空间：HB 事后观测、在线 bandit、只在 6 个固定的现成 harness 里挑；LAHE 事前打分，对原子编辑 δH 算 ΔU，并会生成新的 harness 变体。
  - 不同 5：HB 的 L_h（|A| 均值）在 LAHE 中没有直接对应，最接近的是 spec 里"可训练轨迹比例"基线。
- 实验设置：Qwen3.5-2B，Dr.GRPO，Adam 1e-6 常数，KL 0.05，B=8，G=8，150 步，4 GPU，动态采样丢弃零方差组；2,000 个 ClawGym 任务 × 6 harness = 12,000 行；基线：6 harness 全局混洗、OpenClaw+Codex 双 harness 混洗、未训练 base；所有训练臂同优化器、同步数。未报告种子数或重复运行。
- 关键结果（表 1）：PinchBench（训练内 harness OpenClaw，held-out 任务）均值 HB 0.506，双混 0.493，六混 0.331，base 0.330。ClawEval（训练外 harness 与任务，161 题，N=3）：Pass³ HB 43/161（26.7%，与 base 持平），两种混合都低于 base；pass@3 HB 41.6%，六混 38.5%，base 36.0%；均分 HB 0.556，base 0.534。调度只是温和倾斜，最终访问次数 21–32（附录 F）。
- 局限：作者说明 c/√(n+1) 只是实现选择，不是新 regret 结果。我看到的：(1) 没有 L-only、T-only 或 α 消融，无法判断 T 有没有贡献；(2) 原始 T_h 只在约 ±0.03 内波动（图 D.1），成对余弦围绕 0 正负摆动（图 E.1），信噪比可疑；(3) 单次运行，PinchBench 相对双混只高 1.3 点，无置信区间；(4) 双混在 coding、CSV、memory 等类别更好（表 B.1）。
- 与 LAHE 的关系：
  - 覆盖组件：VALU，重合度中高。"用梯度对齐给 harness 打分并据此分配训练"是直接先例，审稿人可能会把 VALU 看成"HB 的 T 把参照换成 H_serve 奖励梯度，再加 LESS"。协同进化循环和 H_serve 评测重合度低。
  - 差异空间：参照方向是部署验证奖励梯度而非训练 harness 间一致性；事前评估可编辑的原子干预，而非事后观测固定臂；SFT 数据梯度与 RL 奖励梯度的跨目标对齐；与 LOHI 配合生成新干预。
  - 可借用：sketch 做法（最后 4 层、排除 embedding/输出头、按 numel 比例坐标子采样、d=65,536）可直接用于 LAHE 的 g_R/g_H 存储；跨臂合并的滑窗 min–max；harness-pure batch。图 D.1/E.1 的余弦量级可作为 LAHE Phase 2 必须超过的噪声参照。
  - 是否作 baseline：应作为选择器基线。实现：把 LAHE 的候选干预当臂，按 HB 规则（|A| + 与其他候选 EMA 的余弦）选；再做一个"把 T 的参照换成 g_R"的变体，用来拆出"参照方向"这一项的贡献。
- 原文关键句："it observes learnability—the mean absolute advantage on the batch—and transferability—the cosine between a low-dimensional gradient sketch of the current harness and exponential moving averages of the remaining harnesses."（Abstract）

## [2607.21419] PATS: Policy-Aware Training Scaffolding for Agentic Reinforcement Learning（PATS）
- 基本信息：arXiv v2 2026-07-30；北京大学软件与微电子学院、腾讯；版权行标注 AAAI 2027；代码 https://github.com/shi-yipeng/PATS。
- 问题与动机：长程任务里弱策略反复犯同样的错，GRPO 组内没有对比。推理时好用的技能不一定对训练有用：提示太少导致系统性失败，提示太全会抑制泛化。作者认为该问的是"当前策略需要什么样的技能，才能产生更有信息量的 rollout 组"（§1）。
- 方法：
  1. 训练期 scaffold B_k = B_gen ∪ (∪_τ B_task,τ) ∪ B_mistake（式 5），按任务类型渲染成上下文 z_{τ,k}。部署目标是无 scaffold 的回报 J_deploy(θ)=E_{ξ∼πθ(·|q,∅)}[r(ξ)]（式 2）。
  2. 每轮 rollout 读冻结快照。同一批轨迹既做 GRPO 更新，也构造证据卡：组成功率、失败轨迹里反复出现的环境反馈、成功轨迹中更常见的动作模式、代表性轨迹（只含观察和动作，不含 think 文本）（式 9–10）。
  3. 控制器：任务类型成功率 EMA s̄（系数 0.1）与容量压力 p_k = max(|B_k|/N_max, Tok(B_k)/L_max)（式 13）映射为 FORCED_PRUNE（p≥1）、COMPRESS（s̄≥ρc）、REVISE（ρr≤s̄<ρc）、EXPAND（s̄<ρr）（式 14）。1.5B ALFWorld 用 ρr=0.30、ρc=0.85，容量 30 条/2,000 token（表 6）。
  4. 冻结的 Qwen2.5-7B refiner 只能提 4 类 JSON 编辑；确定性验证器检查格式、新条目至少 2 张证据卡、去重、模式预算和容量，通过后原子提交，下一轮才生效（表 5）。
  5. RL 前做一次 scaffold 接口 SFT（用 SkillRL 公开数据，共 81 步）。
  6. 附录 C：二值奖励下组内出现成败混合的概率 1−(1−p)^n−p^n 在 p=1/2 取最大，作为 REVISE 区间的理由。作者明确说这不是收敛保证，也不是要把成功率维持在 50%。
- 实验设置：ALFWorld、WebShop（Qwen2.5-1.5B/7B-Instruct），7 个搜索增强 QA（7B）；GRPO 150 步，组大小 8，3 个种子；基线 GRPO、RLOO、SKILL0、SkillRL（含测试期保留技能版本）；1.5B ALFWorld 一次运行约 180 GPU 小时，refiner 请求 831 次（附录 B.1）。
- 关键结果：
  - 无 scaffold 部署（表 1）：ALFWorld 1.5B 80.71±1.54，GRPO 67.86；7B 89.29，GRPO 71.67，保留技能的 SkillRL† 91.43；WebShop 7B SR 78.40，GRPO 57.60。撤掉 scaffold 对 ALFWorld SR 的影响为 +1.66（1.5B）/−0.71（7B）点（§4.1）。
  - 消融（1.5B ALFWorld，表 3）：去掉训练 scaffold 73.57（−7.14）；50 步后冻结 −3.57；去掉 REVISE −12.62；只 EXPAND −7.85；SkillRL 式静态库热启动 70.24（−10.47）。7B WebShop 上只 EXPAND 降 20.7 点且方差 ±24.3（表 8）。
  - 推理有用不等于训练有用（附录 B.5）：固定策略重放中，静态 55 条技能库在 5 个 checkpoint 上都提高即时 SR（基座 checkpoint 相对提升 37.8%），但用它热启动训练后，无支持 SR 为 70.24±7.73，低于空库起步的 80.71±1.54（表 10）。案例 B：静态库 7/8 成功、σr=0.331，PATS 当前 scaffold 4/8 成功、σr=0.500（图 15）。
  - NLL Gap：ΔNLL = L_free − L_skill（式 19）在 50 步后相对下降 38.3%（图 4）；但该诊断只覆盖 2 个 gamefile。
- 局限：作者说明 NLL 诊断只覆盖 2 个 gamefile，只能算受控分布内的内化证据；阈值是经验值。我看到的：控制信号只是成功率区间，作用是把任务维持在"可学区"，与学习方向无关；refiner 的编辑没有"对学习有没有用"的打分，验证器只查格式和证据数；策略直接在带 scaffold 的上下文 πθ(a|q,z) 上做 GRPO，不做任何监督转换，撤除后性能基本不掉，这说明"转换"未必是必需的。
- 与 LAHE 的关系：
  - 覆盖组件：LOHI，重合度中。在训练中按学生状态动态修改训练期支持，部署时撤除。动机层面重合度高："推理有用≠训练有用"已被它实证。VALU 低，信号是成功率不是梯度。F2S 低，但对其必要性构成反证压力。H_serve 评测中（部署 = 去掉 scaffold）。
  - 差异空间：LAHE 的选择信号是部署奖励梯度对齐，PATS 是成功率阈值；LAHE 的干预维度是反馈粒度、恢复委托、观察呈现，作用于具体失败状态，PATS 是任务类型级的文本技能；LAHE 用 SFT + 转换后的监督，PATS 用 GRPO 直接在带提示的上下文上学。
  - 可借用：NLL Gap（式 19）作为内化程度诊断；证据卡 + 确定性验证 + 原子提交的工程模式；表 9 的固定策略重放协议（同一 checkpoint、同一批任务、不同支持条件，测 SR、组内奖励标准差 σr、动作熵、状态覆盖）。
  - 是否作 baseline：应作为"按可学性（成功率/组方差）选干预"的基线，对应 spec 里的 GEPA-Trainable Rate。实现：用 PATS 的 EXPAND/REVISE/COMPRESS 阈值规则替代 VALU 选择 LOHI 候选，其余流程不变。
- 原文关键句："The key question is not which skills maximize the model's instant performance, but rather: what kind of skills does the current policy need to generate more informative rollout groups for policy optimization?"（§1）

## [2610.18807] SkillScaffold: Scaffolding Agentic RL with Policy-Adaptive Skill Credit Assignment and Selective Injection（SkillScaffold）
- 基本信息：2026-10-13；浙江大学、中国科学院大学、快手、浙江科技大学；代码 https://github.com/Vaidurya00/SkillScaffold。
- 问题与动机：技能式 RL 要决定是否注入技能、注入哪个。直接用 rollout 估计 U_DR(s;x)=E[R|x,s]−E[R|x,∅]（式 4）每题需要 (M+1)K 条额外 rollout，而且不稳定：两次独立估计的符号不一致率在 K=1 时为 23%，K=8 时仍有 16%；额外 rollout 从 5 条加到 40 条，能区分开候选的题目只从 32% 升到 55%（图 2）。技能收益还取决于当前策略：100 道题里 28 道同时有正效应和负效应的候选；无技能 probe 多数成功时，候选平均效应为负（图 3）。
- 方法：
  1. 同一个策略扮演两个角色：Executor 采 N 条无技能 Scout 轨迹，由验证器分成成功集 S_x 和失败集 F_x；Generator 根据带结果标签的 Scout 证据生成 M 张技能卡（式 5–6）。
  2. 低成本效用估计（核心公式，式 7–8）。对固定 Scout 轨迹 τ 中 Executor 生成的推理与动作 token u_{1:T}：
     - ℓθ(c;τ) = (1/T) Σ_t log π^exec_θ(u_t | x, c, τ_<t)
     - d(s,τ) = ℓθ(s;τ) − ℓθ(∅;τ)，即平均 token 对数似然比 (1/|I|)·log[pθ(τ|x,s)/pθ(τ|x,∅)]（式 14）
     - 全成功组：U_grp(s;x) = (1/|S_x|) Σ_{i∈S_x} d(s,τ_i)
     - 全失败组：U_grp(s;x) = −(1/|F_x|) Σ_{i∈F_x} d(s,τ_i)
     - 混合组：U_grp(s;x) = (1/(2|S_x|)) Σ_{i∈S_x} d(s,τ_i) − (1/(2|F_x|)) Σ_{i∈F_x} d(s,τ_i)，成功与失败证据各占总权重 1/2，与两类数量无关（命题 1）
     - 锚点变体：U_anc(s;x) = d(s, τ_{a_x})，只用第一条成功 Scout（式 9）
  3. 正门控选择：取 j* = argmax U_j，只有 U_{j*}>0 才注入，否则保持无技能（式 10）。
  4. 用 s* 再采 L 条 Post-Scout。N+L 条轨迹组成 Executor 的 GRPO 组，用环境奖励；M 张技能文本组成 Generator 的 GRPO 组，奖励为 sg[U_j]（锚点版裁到 ≥0）；总目标 J = J_exec + λ_gen·J_gen + η_gen·H_gen，λ_gen=0.1（式 11–12）。
  5. 理论（附录 C）：若 |Û_j−U_j|≤ε，排序遗憾 ≤2ε，弃权时 max U ≤ ε；在"局部校准" G(s;x) ≥ aU − b 假设下，阈值 t ≥ ε + b/a 可保证下游增益非负（命题 2–3）。实验用 t=0，校准假设没有实证检验。
  6. 成本：不需要候选专属的环境 rollout，额外开销为 O(MN) 次前向打分；N=M=L=4 时每次更新 8 条环境轨迹 + 20 次轨迹-上下文打分（附录 C.4）。
- 实验设置：Qwen3-8B；ALFWorld（训练 3,553，评测 134 valid-unseen）、WebShop（按类别分 ID/OOD）、ScienceWorld 电学子集、τ²-Bench（从同一 SFT checkpoint 起）；训练 100/200/160/200 步；基线包括 ReAct、Reflexion、Mem0、ExpeL、MemP、GRPO、GiGPO、INSPO、SkillRL、Skill1、Evolving-RL、SEED（表 5）。
- 关键结果：
  - 无技能推理：ALFWorld 94.8，GRPO 85.6，带技能的 SkillRL† 91.2；WebShop 45.1，GRPO 36.5，带技能的 Evolving-RL† 41.8（表 1）；ScienceWorld 77.1 vs GRPO 72.9；τ²-Bench 63.4 vs 60.0（表 2）。
  - 消融（表 3，ALFWorld/WebShop）：完整 94.8/45.1；随机选择 79.9/39.2；打乱候选与效用的对应 82.8/37.1；去掉弃权门控 85.8/39.6；不训练 Generator 89.6/39.5；训练 Generator 但不注入 90.3/41.5。
  - 效用验证（§5.4，同一组候选，独立 rollout 只用于评估）：无技能 61.8%，随机注入 60.1%，强制注入效用 top-1 63.0%，正门控 top-1 67.6%；按效用分五档，实测增益随效用单调上升（图 5b）。
  - 注入率：WebShop 12.1%，ScienceWorld 21.3%，τ² 39.3%（附录 B.3）。全错组 Post-Scout 成功率比 Scout 高 21.1 点（§5.5）。
  - 内化：早期受益的固定队列在后期无技能成功率提升 +19.7（WebShop，CI [0.0,39.5]）/+29.6/+65.0/+16.6（表 4）。
- 局限：文中没有单独的局限节。我看到的：(1) d 衡量的是"技能放进上下文后，当前策略对已有行为的似然变化"，属于上下文空间的相容性，不衡量"用产生的数据训练后部署目标会怎样"；(2) 全失败组的效用是"压低失败行为的似然"，可能偏好任何让模型偏离原行为的技能，不保证偏向正确行为；(3) Executor 直接在带技能的上下文上做 GRPO，没有把轨迹转换为无技能输入的监督；(4) 主表没有种子数和方差；(5) 命题 3 的 a、b 没有估计。
- 与 LAHE 的关系：
  - 覆盖组件：VALU，重合度高。"不额外 rollout、用当前策略的学习相关信号对训练期干预事前打分、排序并弃权"与 VALU 的角色几乎相同。LOHI 中（干预是按题生成的技能卡）。H_serve 评测中（部署 = 无技能）。协同进化中（Generator 随 Executor 一起更新）。
  - 差异空间：(a) 参照：U_grp 用同一道题 Scout 的成功/失败标签，参照是"本题已经观察到的行为"；VALU 用 H_serve 下独立参考任务的奖励梯度，参照是部署目标，且与候选数据分离。(b) 空间：U 在上下文空间做零阶差分，不求梯度；VALU 在参数空间预测一步训练后的变化。U_grp 的形式是 Σ_i w_i·sign_i·[log p(τ_i|x,s) − log p(τ_i|x,∅)]，等于把 REINFORCE 的"优势加权对数似然"从"对 θ 求导"换成"对上下文求差"，可以看成 VALU 的前向版近亲。(c) 干预粒度：技能卡从任务开头注入；LOHI 在具体失败状态上改反馈粒度和恢复委托。(d) SkillScaffold 没有 F2S。
  - 可借用：U_grp 公式可直接作为 VALU 的廉价替代和对照；§5.4 的验证协议（同一候选集、独立 rollout 测真实增益、按效用分档画增益曲线、比较 forced top-1 与 gated top-1）正是 LAHE RQ2 需要的实验；正门控弃权；图 2 的"rollout 估计不稳定"数据可作为 LAHE 不用执行成功率选候选的论据。
  - 是否作 baseline：必须作为 VALU 的首要对照。实现：对每个 LOHI 候选 δH，在同一批学生 Scout（包括从失败状态起的轨迹）上计算 d(δH,τ) 和 U_grp，按它选候选。如果它选出的候选与 VALU 一样好，VALU 的反向传播成本就很难辩护。
- 原文关键句："we keep the Scouts fixed and compare how the current policy scores the same behavior with and without each candidate skill."（§4.3）

## [2609.22247] CHART: A Harness-Rotation Curriculum for Harness-Robust Search Agents（CHART）
- 基本信息：2026-09-05；Amazon；文中未给代码链接。
- 问题与动机：固定 harness 下 RL 学到的并行搜索是 harness-local 的。模型在自己的训练 harness 上 91% 的回合并行，换到仍要求并行的 harness 只有 45%，换到不提并行的只有 2%（§1）。静态 harness 增强也不行：小池子很快饱和，组内并行/串行的奖励对比消失；大池子把每个 harness 的 rollout 预算摊得太薄。
- 方法：
  1. 33 个由 Claude Code 编写的系统提示 harness，分为 A 显式（10）、B 隐式（9）、C 框架（9）、D 极简（5）。A/C 提示或框定并行，B/D 从不提并行（附录 A）。
  2. 奖励只看结果：r = r_correct + 0.1·r_format，不奖励并行本身。
  3. 活跃窗口保留 N 个 harness。每 20 步做一次轻量评测（每个 harness 50 题）估计 PR%（并行回合比例），PR% ≥ 0.85 即毕业（式 1）。
  4. 补位：从未毕业的候选中，选 PR% 最接近 c=0.60 的（带宽 [0.40,0.80]）（式 2）。N>1 时只替换毕业者，其余作为锚点保持稳定。
- 实验设置：Qwen3-30B-A3B-Thinking-2507，GRPO，全局批 512（16 样本 × 32 组），32×H100，200 步；训练数据为 MiroVerse 中基座通过率在 (0,0.60] 的 16,712 题；评测：池内 33×150、held-out 12×150（全部不提并行）、购物 OOD 19×200（新任务和新搜索环境）；pass@1，温度 1.0。
- 关键结果（表 2）：CHART-3 在 held-out harness 上 PR% 89%，所有固定池最高 5%；held-out pass@1 0.513 vs fixed-3 0.496；购物 OOD 0.437 vs 最好的固定池 0.381（+5.6pp）。CHART-9 失效（cue-free PR% 7%）。消融：随机补位比不轮换的 fixed-3 平均 pass@1 低 12pp（表 7）；按 EMA 即时毕业时 held-out pass@1 为 0.372，只在定期评测时毕业为 0.513，前者全程只毕业 4 个 harness（表 8–9）。作者认为达标后继续训练的"过冲"阶段是行为固化为默认的地方。Meta-harness 搜索在 CHART-3 上比 base 高 12.6pp（deep-research，表 4）；3×3 模型×harness 交叉中，训练后行内极差从 10.2pp 降到 2–4pp（表 5）。
- 局限：作者承认只研究并行搜索一种行为、一个基座模型，只改系统提示，不改工具接口。我看到的：选择信号是行为频率，不是任务收益或梯度；harness 只是措辞变体，不提供额外信息或纠错；没有报告种子数，pass@1 只跑一次。
- 与 LAHE 的关系：
  - 覆盖组件：协同进化循环，重合度中低（训练期 harness 的选择随模型当前状态变化）；H_serve 评测中（在未训练、无提示的 harness 上测行为保留）；VALU、LOHI、F2S 低。
  - 差异空间：CHART 追求对未知部署 harness 的鲁棒，LAHE 追求固定 H_serve 下的能力提升；CHART 的 harness 不携带教学信息，LAHE 的干预改变反馈内容；CHART 用"可学带"，不用学习方向。
  - 可借用：fixed-1 的"自身 harness 91% → 无提示 harness 2%"是"训练期提示依赖导致部署失效"的干净证据，可用于 LAHE 动机和 F2S 必要性论证；cue / cue-free 分组报告；"随机补位最差"说明候选选择本身决定成败，可支持 LAHE 研究选择器的价值。同时是一个警示：EMA 即时毕业失败说明切换太早有害，LAHE 的一步局部效用天然偏向贪心切换。
  - 是否作 baseline：作为"可学带"选择器的另一实例，可与 PATS 合并成一个基线（选能让目标行为或成功率落在 [0.4,0.8] 的候选），不必单独复现。
- 原文关键句："rotation is only as good as what it rotates in."（§5.4）

## [2609.04518] Multi-Harness Reinforcement Learning for Coding Agents: Training Gains and Harness Dependence（Multi-Harness RL）
- 基本信息：v2 2026-10-09；NYU、University of Washington、USC、Columbia、Dimension Gate；代码计划发布，投稿时未公开（附录 E.1）。
- 问题与动机：多 harness RL 的增益中，有多少只是学会了训练 harness 自己的工具和反馈？在同一任务内跨 harness 合并做 GRPO 归一化（Cross），会让"全成功 harness vs 全失败 harness"产生非零优势，这种额外信号是否帮助迁移？
- 方法：
  1. 冻结数据离线回放：在 SWE-Gym 上用 Aider、OpenHands、Qwen Code、SWE-agent 采集，保留池化后成败混合的 183 题，共 5,543 个 episode、81,216 条记录。两臂从同一 Qwen3-8B SFT checkpoint 出发，唯一差异是归一化分组。
  2. A^Within = (r − μ_{x,h})/(σ_{x,h}+ε)，A^Cross = (r − μ_x)/(σ_x+ε)（式 2）。辅助臂：Coverage-matched（把 Cross 的 55.1% 优势置零，使非零数与 Within 相同）；Residualized（先减去该 harness 在其他题上的平均奖励再池化，式 4）。
  3. 诊断：只用标量优势预测生成它的 harness，报告相对打乱标签基线的超额准确率；动作类别分布的 Jensen–Shannon 散度。
- 实验设置：SWE-bench Verified 500 题；4 个源 harness + 训练外 weak-ReAct；lr 3e-7，KL 0.01，1 epoch，81,200 个优化步；3 个训练种子；任务级 bootstrap 置信区间，并报告 80% 功效下的最小可检测效应 MDE80。
- 关键结果：源 harness 平均增益 Within +0.48pp、Cross +0.77pp（Cross−SFT 的 99% Bonferroni CI 为 [−0.21,+1.75]，含 0）；harness 之间极差 7.13pp（Aider 2.14% 到 OpenHands 9.27%），远大于模型变体之间的 0.91pp（图 2、表 4）。Held-out：k=8 时 Cross−SFT +0.13pp、Within−SFT −0.03pp，都不显著；三种子平均 Cross−Within +0.16pp，CI [−0.41,+0.72]（表 6）。Within 下 55.1% 轨迹优势为 0（表 1）；Cross 的优势能预测 harness 身份，超额准确率 +4.48pp（表 9）。同一 harness 下 SFT 与 Cross 的动作分布 JSD 为 0.0003–0.0029 bit，同一模型跨 harness 为 0.17–0.35 bit（表 10）。MDE80 在 k=4 时 1.19–1.42pp，k=8 时 0.88–1.14pp（表 7）；同配置重跑约 6% 题目结果不一致（附录 B.2）。
- 局限：作者承认只用固定数据，不研究在线交互；harness 差异不能归到具体组件；绝对解决率低（约 2–10%）；没有和单 harness 训练比较。我看到的：所有 RL 臂的增益都低于检测阈值，这项研究的统计功效本身不足以区分方法。
- 与 LAHE 的关系：
  - 覆盖组件：H_serve 迁移评测，重合度中（方法学层面）；预算公平对照，中（同数据、同步数、只改一个变量）；VALU、LOHI、F2S 无。
  - 差异空间：它不选也不改 harness，问题本身与 LAHE 不重合，主要是它的统计结论约束 LAHE 的实验设计。
  - 可借用：任务级配对 bootstrap + MDE80；"源 harness 增益"和"部署 harness 增益"分开报告；动作分布 JSD 作为行为变化诊断；"由优势预测 harness 身份"的泄漏诊断。对 LAHE 的具体提醒：如果把同一失败状态下不同 LOHI 干预的重放轨迹放进同一个比较组或一起训练，优势和标签会编码"用了哪种干预"，模型可能学到依赖该干预的行为（对应 Cross 的 +4.48pp）。
  - 是否作 baseline：不作方法基线，作为评测协议模板。
- 原文关键句："Even after multi-harness RL, the observed performance differences across execution interfaces remain substantially larger than either the gains from training or the differences between normalization rules."（Abstract）

## 本组小结

### 对 LAHE 创新性的威胁（按严重程度排序）
1. **SkillScaffold（最高）**：已经做到"事前、低成本、相对当前策略的学习信号给训练期干预打分，正门控弃权，部署时撤除"。随机选择 79.9 vs 完整 94.8（ALFWorld）的消融和效用分档验证，正是 VALU 想证明的东西。LAHE 剩下的差异：参照方向来自 H_serve 独立参考任务的奖励梯度，而不是同题 Scout 标签；参数空间的一步更新预测，而不是上下文空间的似然差；干预在失败状态上改反馈形式；F2S 转换。必须把 U_grp 作为 VALU 的首要对照，并说明 VALU 在什么情况下更好，例如候选干预改变的是后续训练数据而不是对已有行为的解释力，或者同题成败标签与部署目标不一致时。
2. **HarnessBandit（高，机制层面）**：已用"梯度 sketch 余弦"作为 harness 分配信号，"用梯度对齐选 harness"本身不能再算新意。LAHE 要强调三点：参照方向是部署奖励梯度而非训练 harness 间一致性；跨目标（SFT 数据梯度 vs RL 奖励梯度）；事前评估可编辑的干预而非事后观测固定臂。
3. **PATS（中高，叙事层面）**：已实证"推理有用的支持≠训练有用的支持"（静态库即时 SR 更高，最终无支持 SR 低 10.47 点），并按策略能力编辑训练期 scaffold、部署撤除。LAHE 不能把这个现象写成自己的发现，只能作为已知动机，新意必须落在"用什么信号选"上。
4. **HAT（中）**：已做 checkpoint × 部署 harness 全矩阵的撤除评测，并用 cue dropout 把训练期提示从输入中删掉、保留动作标签。H_serve 评测本身不是新意；F2S 的新意只剩"合法性过滤（剔除依赖 H_serve 下不可得信息的样本）"和"数据来自学生自己的失败状态"。
5. **CHART、Multi-Harness RL（低）**：主要提供证据和方法学参照。

### 三项核查的总体结论
- 用学习信号选/改 harness：HarnessBandit（优势 + 梯度余弦，只选）和 SkillScaffold（似然比，选 + 训练 Generator 来改）是；PATS、CHART 用成功率或行为频率的"可学带"；HAT、Multi-Harness RL 不选。没有一篇用"部署 harness 下的奖励梯度 × 候选 SFT 数据梯度"。
- 撤除支架/固定部署 harness 评测：HAT（全矩阵）、PATS、SkillScaffold（无 scaffold）、CHART 与 Multi-Harness RL（held-out harness）都有；HarnessBandit 有训练外 harness 评测。没有一篇把"固定一个 H_serve，比较不同训练期干预带来的 Δ_transfer，并对齐监督 token 预算"作为主指标。
- 同一失败状态比较不同干预：没有一篇做到。最接近的是 SkillScaffold（M 个候选在同一组固定 Scout 上打分，但不从失败状态重放）、PATS 表 9（固定策略重放，任务级）、HAT 附录 F（同一参考状态只变输入提示，仅用于评测）。这是 LAHE 目前最干净的空白。

### LAHE 最值得借用的东西
- SkillScaffold 的 U_grp 公式和 §5.4 验证协议（forced top-1 vs gated top-1，效用分档 vs 实测增益）。
- HarnessBandit 的梯度 sketch 实现细节和跨臂合并的滑窗归一化。
- HAT 的 HGap/Δ/Worst 报告格式、Direct vs Layered 对照、teacher-forced 配对探针。
- PATS 的 NLL Gap 内化诊断和固定策略重放协议。
- Multi-Harness RL 的配对 bootstrap、MDE80、"优势泄漏干预身份"诊断。

### 发现的 LAHE 方法或理论缺陷
1. **梯度信号信噪比**：HarnessBandit 在 2B 模型上的原始跨 harness 余弦只有约 ±0.03，成对余弦围绕 0 正负波动（图 D.1、E.1）。LAHE 的 g_R 来自稀疏奖励 REINFORCE，g_H 来自少量转换样本，−g_Rᵀg_H 可能被噪声主导。Phase 2 应先用两半样本独立估计，报告符号一致率（可对照 SkillScaffold 图 2 中 rollout 估计 16–23% 的符号不一致率）。
2. **F2S 的必要性没有被证明，且存在反证**：PATS 和 SkillScaffold 都直接在带提示的上下文上做 GRPO，撤除后性能几乎不掉（PATS ALFWorld +1.66/−0.71 点）。另一方面，HAT 显示 Direct SFT 在弱 harness 下崩溃（16.51–32.45 vs Base 59.93）。LAHE 需要三臂消融：带反馈直接训练 / HAT 式 cue dropout / F2S（含合法性过滤），监督 token 对齐。spec 里的 B10 只测"部署时保留反馈"，覆盖不了这个问题；另外 RL（PATS、SkillScaffold）与 SFT（HAT、LAHE）下结论可能不同，需要说明 LAHE 属于哪一侧。
3. **一步局部效用的贪心偏差**：CHART 显示 harness 达标后继续训练（过冲）才让行为固化成默认，提前切换（EMA 毕业）使 held-out pass@1 从 0.513 降到 0.372。VALU 的单步 ΔU 偏好"当前梯度对齐最大"的干预，可能系统性低估固化阶段的价值。实验中应加入"同一干预持续 k 轮"的对照或多步验证。
4. **统计功效**：Multi-Harness RL 在 500 题上的 MDE80 约 0.9–1.4pp，同配置重跑约 6% 题目结果不一致。LAHE 若只在单一 H_serve 上测 Δ_transfer，需要提前做功效计算，否则 VALU 与基线的差异可能检测不出来。
5. **配对重放的身份泄漏**：同一失败状态的多个干预重放如果放进同一比较组或一起训练，优势和标签会携带干预身份（Multi-Harness RL 中 Cross 优势预测 harness 身份超额 +4.48pp），模型可能学到只在某种干预下才出现的行为。F2S 和合法性过滤应显式处理这一点。
