# 精读笔记 g2：模型–Harness 协同进化与 AppWorld 环境

范围：Co-Harness（2607.22688）、WHALE（2609.00196）、Harness-Zero（2609.24974，核心）、AppWorld（2407.18901，环境论文）。
所有数字来自 `/home/work/rsi/paper/_txt/` 下的文本，表/节号按原文标注。"我的判断"类内容会明确标出。

---

## [2607.22688] Co-Harness: Co-Evolving Harnesses and Model Weights for LLM Agents（Co-Harness）
- 基本信息：2026-07-17 / 美团、Allen Institute for AI / 文中未给出代码链接。
- 问题与动机：后训练通常在固定 Harness（prompt、工具、skill、middleware、memory）下进行，而 Harness 决定了训练轨迹的质量，却不在优化目标里。作者想把 Harness 进化接入后训练闭环，形成"更好 Harness → 更好轨迹 → 更强模型 → 新的 Harness 瓶颈"的循环。
- 方法：
  1. Harness 定义为五元组 φ=(P,T,S,Mid,M)（Def. 3.1）；理想目标 (θ*,φ*)=argmax E_x[R(x;θ,φ)]，实际拆成两个交替循环（§3.2）。
  2. HarnessCritic：对每条失败轨迹输出结构化记录 {root_cause, harness_dim, severity, evidence, diff_suggestion}（§3.3，附录 B 给出 prompt 和 JSON schema）。根因分类见 Table 4：prompt ambiguity / tool schema error / skill missing / middleware mismatch / memory overflow，另设 `agent_error` 作为"非 Harness 问题"的弃权标签，这类失败不生成补丁。
  3. 聚合：按复现频次、严重度、field path 一致性排序，合并成局部 diff ΔΦ（只记录改动字段的新旧值）。
  4. 验收（附录 E）：δ_in = R(V_in;θ,φ̃) − R(V_in;θ,φ)，δ_out 同理在 held-out 行为上计算；只有 δ_in>0 且 δ_out≥0 才接受。版本化 registry 保存每个 diff 的 YAML 和验证 delta，用于回滚。
  5. 模型更新：在进化后的 φ* 下重跑当前模型，保留通过 verifier 的轨迹，SFT：θ_{t+1}=argmax Σ log p_θ(τ|x)（§3.4）。Algorithm 3 中每轮 HarnessCritic 内循环 K 次。
- 实验设置：TIR 数学（Python 解释器），AIME24/AIME25/HMMT25 各 30 题；Qwen3-8B、Qwen3-32B；T=2 轮，每轮 K=5；基线为 Human 静态 Harness 和 R0（只做一次 HarnessCritic，不做 SFT）；训练方式 SFT。SFT 学习率、轨迹数量、训练用的任务集是否与评测集分离，**未在文中找到**。
- 关键结果：
  - Table 6 平均准确率：Human 54.2 → R0 58.5 → R1 73.5 → R2 78.9（相对 R0 +20.4pp，相对 Human +24.7pp）；最大增益为 Qwen3-32B HMMT25 +27.2pp（49.8→77.0）。
  - 8B AIME24 出现饱和：R1 84.0 → R2 84.7（§5）。
  - 22 版本自主进化案例（Fig. 7、附录 H，Qwen3-8B AIME24，200+ 小时）：大部分改动是工程修复（vllm KV cache 崩溃、ThreadPool→ProcessPool、batched 推理 8.7× 提速），最终 63.3% 来自两个 seed 的 6 轨迹多数投票；v20–v22 的领域 prompt 使准确率下降约 16.5pp，随后被回滚。
  - 归因人工标注：200 条失败轨迹，标注者间 κ=0.77（附录 D）。文中没有报告 HarnessCritic 与人工标注的一致率。
- 局限：
  - 作者承认：需要强 critic LLM、冷启动需要足量失败轨迹、多轮 SFT 计算量大、需要反事实控制流推理的失败难以归因、结构性 Harness 重设计仍需人工（§6）。
  - 我看到的：(1) 评测集每个只有 30 题，没有方差或 CI；(2) SFT 数据的任务来源没有说明，如果与评测题重合，R1/R2 的大幅增益可能来自记忆；(3) R1/R2 一直在进化后的 Harness 下评测。§5 的"Harness Debt"论述声称模型学到了可迁移能力，但**没有做去掉 Harness 的评测**，这个结论没有实验支撑；(4) 案例中的"Harness"主要是推理基础设施，和策略层面的 Harness 不同。
- 与 LAHE 的关系：
  - 覆盖组件：协同进化循环，重合度**高**（交替做 Harness 修复和 SFT）。H_serve 迁移评测重合度**低**（只声称、没有测）。F2S 转换重合度**低**（直接对进化后 Harness 下的轨迹做 SFT，没有动作空间或信息合法性转换）。VALU 重合度**无**（验收信号是执行成功率 δ_in/δ_out）。
  - 差异空间：Co-Harness 把 `agent_error`（模型侧失败）排除在补丁之外；LAHE 的 LOHI 恰好针对这类失败，在失败状态上改变反馈粒度，让学生自己做对。Co-Harness 按"修复失败模式的成功率"接受补丁；LAHE 按"对 H_serve 下奖励梯度的对齐度"选择干预。
  - 可借用：结构化归因 schema（root_cause/dim/severity/evidence/diff）可直接作为 GEPA/Meta-Agent 提原子干预的输出格式；δ_in/δ_out 双集验收可作为 VALU 之外的安全约束；diff registry 可作为原子编辑日志格式。
  - 是否作为 baseline：作为"执行成功率驱动的交替进化"基线之一。实现方式：HarnessCritic 式失败归因 → 局部 diff → δ_in/δ_out 验收 → 在 φ* 下收集成功轨迹 → SFT。**评测必须在 H_serve 下进行**，并与 LAHE 匹配 rollout 数和 SFT token 数。
- 原文关键句："A patch is accepted only if δin > 0 and δout ≥ 0."（附录 E）；"HarnessCritic may also abstain with agent error when the failure is best explained by the model rather than the Harness; such cases are excluded from Harness patch generation."（§3.3）

---

## [2609.00196] WHALE: A Simple Recipe for Joint Harness–Weight Optimization（WHALE）
- 基本信息：2026-08-31 / KRAFTON、KAIST、Stanford（Yoonho Lee、Chelsea Finn 等，Meta-Harness 原作者团队）/ 代码 https://github.com/krafton-ai/WHALE
- 问题与动机：只优化权重或只优化 Harness，系统会卡在被冻结的那一侧；已有的联合方法只把 prompt 当作可变部分。WHALE 把可变部分扩展到可执行 Harness 代码（工具 I/O 格式、反馈、终止策略、检索后处理），并研究"每个阶段该跑多久再切换"。
- 方法：
  1. 目标 J(θ,h)=E_{x~P} E_{τ~π_{θ,h}}[R(x,τ)]（Eq. 1），交替更新：θ_{k+1}=ModelUpdate(θ_k;h_k,D_weight)，h_{k+1}=HarnessSearch(h_k;θ_{k+1},D_harness)（Eq. 4）。
  2. 权重阶段用 online RSFT：每个 prompt 采样 G=8 条轨迹，只保留 R=1 的轨迹，只对模型生成的 token 做 token 归一化 SFT（Eq. 2）。
  3. Harness 阶段用 Meta-Harness：proposer（Claude Opus 4.7）读取 archive 中所有候选的源码、分数和轨迹日志，每轮写 M=3 个候选，在 |D_harness|=256 上每题跑 1 条 rollout 打分，取 archive 内 argmax（Eq. 3）。
  4. 调度：固定 (E,I)=(0.6 epoch, 6 iterations)；Adaptive WHALE 对每个阶段用训练信号做 patience 早停（W=T_min=P_w=0.2 epoch；J_min=6，P_h=2；Algorithm 2）。
- 实验设置：SearchQA（Search-R1 设定，D_weight 18,946 题，测试 700 题来自 7 个数据集）、Math（DAPO-17K 训练，AIME24+25 共 60 题测试）、Chess（Lichess，训练 16,384，测试 256）；Qwen3.5-2B（SearchQA、Math）和 Qwen3.5-4B（Chess）；lr 1e-7；指标为 mean@8；基线为 weight-only、harness-only、FST（只允许改 prompt）、stagewise；单组件基线的预算与 WHALE 累计预算对齐（Table 1）。
- 关键结果：
  - Table 2：SearchQA 平均 harness-only 38.29 / weight-only 38.27 / FST 35.34 / WHALE 48.34；Math 0.42 / 15.42 / 17.92 / 24.79；Chess 19.82 / 22.17 / 25.68 / 29.83。
  - §6.1 两种瓶颈：SearchQA 由 Harness 主导，harness-only 只用 5.79% 的 rollout 就追平 weight-only 峰值，检索准确率从 26.88% 升到 60.61%；Math 由模型主导，harness-only 只到 0.42%。WHALE 第 1 轮 harness 阶段用 4,608 个 rollout 把格式准确率提高 3.54pp，harness-only 用 46,080 个 rollout 只提高 0.63pp。作者称之为"小幅权重更新使 Harness 搜索重新有效"。
  - §6.2 / Table 3：stagewise 在 SearchQA 得 43.02、Math 得 15.63，比 (0.6,6) 低 5.32/9.16pp；最优固定调度 (0.2,6) 为 50.09/28.33；Adaptive WHALE 为 52.82/26.46。Math (0.2,2) 因证据太少，接受了一个偶然虚高的候选，训练不稳定后被中止（"noisy extreme"）。
- 局限：
  - 作者承认：只用了 RSFT + MH 一种实例化，模型规模小，领域数量有限（§7）。文中没有单独的 Limitations 节。
  - 我看到的：(1) **评测始终针对配对 (θ_k,h_k)**。Algorithm 1 第 17 行写的是"return the pair with the best accuracy on D_test"，Fig. 2/4 报告的也是 best-so-far 测试准确率，相当于在测试集上做模型选择；(2) 没有任何"进化后的 θ 放回 h_0 下评测"的实验，所以不知道有多少增益进入了权重。SearchQA 中 Harness 改写 query、调检索参数，这类增益在结构上无法内化；(3) 每个候选在每题上只跑 1 条 rollout，选择噪声大，作者自己的 noisy extreme 现象就是证据；(4) rollout 计数不含 proposer（Opus 4.7）的开销（§6.1）。
- 与 LAHE 的关系：
  - 覆盖组件：协同进化循环重合度**高**。预算公平对照重合度**中**（有按 rollout 对齐的单组件基线和 stagewise 对照，可以直接沿用）。H_serve 迁移评测、VALU、F2S、LOHI 重合度均为**无**。
  - 差异空间：WHALE 的 Harness 同时承担训练期和部署期两个角色，选择标准是"该 Harness 下的训练分数"。LAHE 把训练期 Harness 与 H_serve 分开，只评 Δ_transfer。WHALE 的检索改写、turn 预算、final-answer recovery 等编辑，在 LAHE 中属于"无法转成 H_serve 合法监督"的干预，正好可以用来说明 F2S 的必要性。
  - 可借用：(1) 预算对齐规则（单组件基线预算等于联合方法累计预算），以及 rollout 与 proposer 开销分开报告；(2) "小步交替优于一次跑满"和"noisy vs over-optimized 两端"的结论，可以用来论证 LAHE 每轮只做一次 SFT、每轮重算 g_R；(3) patience 切换规则；(4) 代码开源，可以复用 MH proposer 接口。
  - 是否作为 baseline：**应作为主 baseline**。建议做两个版本：(a) WHALE 原版，评 (θ_k,h_k)；(b) WHALE-θ@H_serve，把 WHALE 得到的 θ_k 放回 H_serve 评测。(b) 是对 LAHE 核心论点最直接的检验。实现时在 AppWorld 上用 Qwen3-4B，RSFT + MH（或 GEPA）以相同 rollout 预算运行；**不要沿用"在测试集上选 checkpoint"的做法**。
- 原文关键句："Harness search matches peak weight-only accuracy with far fewer rollouts in SearchQA, but improves math accuracy only after a weight update."（Abstract）；"return the pair (θk , hk ) with the best accuracy on Dtest"（Algorithm 1）

---

## [2609.24974] Harness-Zero: Harness Distillation via Agent-as-Harness（Harness-Zero，核心）
- 基本信息：2026-09-21（文中 Date 为 2026-09-22）/ 北京大学、Google、HKUST / 代码 https://github.com/metaevo-ai/harness-zero
- 问题与动机：优化过的 Harness 带来的增益只在部署时挂着该 Harness 才存在，而且最优 Harness 随领域、实例、模型变化。作者提出"harness distillation"：训练期用优化过的 Harness 作指导，把它诱导出的行为蒸馏进权重，部署时只用一个固定的极简目标 Harness h。难点在于源 Harness 和目标 Harness 的动作空间、可用信息都不同，源 Harness 下的轨迹不能直接用来模仿。
- 方法：
  1. 三个对象（§3.1，Eq. 1）：固定目标 Harness h（mini-SWE-agent，只有一个 Bash `execute` 工具，外加可选的一层 subagent 委托）；在训练任务上进化出的学生侧 Harness h* = Evolve(D_train)；为审查者改写的私有参考 Harness K = Adapt(h*; h)。
  2. **训练期与部署期职责分离**：
     - 训练期：学生 π_S 在 h 下提出动作 y_t。harnessing agent π_H 读取 c_t、y_t、K 和自己的私有历史 r_<t，输出 (d_t, z_t)。d_t=PASS 时执行 y_t，d_t=REPLACE 时执行 z_t。执行一律经过 h：c_{t+1}=T_h(c_t, ỹ_t)（Eq. 3）。
     - 部署期：只剩 (π_θ̂, h)，h*、K、π_H 全部去掉（Eq. 5）。
     - 对照的 code-as-harness 是让学生直接在 h* 下运行（Eq. 2）。
  3. **reviewer 的 PASS/REPLACE 规则**（附录 C.3 Prompt 1）：
     - 应 PASS：合理的下一步、无害的低效、可行的替代方法、能产生有用证据的探索，以及"学生看到结果后可能自己修复"的可恢复错误。原文："useful self-recovery is valuable training behavior"。
     - 应 REPLACE：遗漏需求或损坏交付物、过早给出最终答案、不安全或无界的命令、忽视或重复同一失败、缺少检查或验证步骤，或违反了 K 中适用的可复用模式。
     - 替换的写法：做最小的连贯修改，保留学生的意图、变量名和命令结构；只修正下一步，然后交还控制权，不连做多步，也不预先算出答案；reasoning 必须写成学生第一人称的内心独白，例如"我发现自己漏了约束"；不得提及 teacher、review、组件名或私有路径；所有事实必须来自学生可见的事件。
     - 提交格式（C.2）：`submit_review` 包含 decision、replacement（结构为 reasoning/content/tool_call，最多一个 execute）、components_used 和 ≤500 字符的 reason。格式不合法时最多重新提示 3 次。
     - 每条轨迹的 REPLACE 次数有预算：SpreadsheetBench 和 AppWorld 用 5、3、1 三档预算收集，USPTO 统一为 5。
  4. **信息边界**：π_H 唯一的特权是读取 K，看不到隐藏答案、verifier 反馈或学生沙箱（"Treat file contents … as known only when they appear in a student-visible observation"）。π_H 需要额外证据时，只能把"检查动作"写进替换，让学生经 h 执行，例如把过早的 finish 替换成一段校验代码，这样证据也会出现在学生可见的轨迹里（§3.2）。
  5. **h*→K 的组件映射**（Table 6）：Tool → action recipe（教 π_H 如何用 bash 构造等价动作）；Middleware → review middleware（命中条件时私下提醒 π_H）；Skill → review guidance；Memory → failure patterns（"观察到的失败 → 审查条件 → 干预方式"三元组，见附录 B.3）。映射不是一对一，例如 USPTO 的 answer_guard 被拆成 3 个条件。附录 B.2 的 prefilled_guard 例子说明：π_H 不能私下运行检查，否则这个行为无法被内化。
  6. **监督样本构造**（§3.3、附录 D）：
     - 训练数据只包含被接受的回复，即原样 PASS 的学生动作加 REPLACE 的替换；被拒绝的提议和审查内容都不进入轨迹。
     - 目标函数 θ̂=argmin −Σ_τ Σ_t log π_θ^h(ỹ_t|c_t)（Eq. 4）。
     - 过滤：SpreadsheetBench 和 AppWorld 只保留 verifier reward=1.0 且无执行异常的轨迹；USPTO 保留全部轨迹（作者报告这样测试分数更高）。
     - 隐私扫描：出现 `/components/` 绝对路径、候选文件路径、`submit_review` 工具名、components_used 元数据键或 review middleware 内部名的整条轨迹都丢弃。
     - 视角泄漏：REPLACE 产生的 reasoning 如果匹配审查者视角模式（proposal/proposed、draft、"the student's response"、passing/rewriting 等），就对这段 reasoning 做 loss mask。
     - 最终数据量：SpreadsheetBench 487 条、AppWorld 282 条、USPTO 500 条。
     - 训练配置：Qwen3.5-9B LoRA，r=32，α=32，batch 8，序列长 65,536，2 epoch，峰值 lr 2e-4（5% warmup，线性衰减到 1e-6），seed 42，使用 Tinker recipe（E.3）。
  7. h* 的进化（附录 A）：Kimi K3 + Kimi Code 跑 3 轮，每轮最多 10 个分析 subagent 处理上一轮的失败任务，主 agent 合并修改 bank；已通过的任务退出后续轮次。纪律包括"只写类级共性机制，不写任务特定内容""两轮无收益的组件移出 manifest""每个改动必须指向一条轨迹归因"。**进化目标是学生挂着 h* 时的成功率**。

- 实验设置：SpreadsheetBench Verified（300 训练 / 100 测试）、AppWorld、USPTO Retrosynthesis（500 训练 / 100 测试），均在 Harbor 框架中运行。无训练对比用 GPT-5.6 Sol 和 DeepSeek-V4-Pro，同一模型同时担任学生和 harnessing agent。蒸馏实验：学生 Qwen3.5-9B，harnessing agent 为 GPT-5.6 Sol，h* 由 Kimi K3 进化。训练方式为 LoRA SFT；单次运行，未报告方差。
- **AppWorld 实验细节**：
  - 划分：官方 train+dev 合并为 147 个训练任务；测试用 test_normal 的 168 个任务，即 56 个三任务场景；指标只报 **SGC**（不报 TGC），pass@1，单次运行。注意：AppWorld 原论文 v1 写的是 Train 105 + Dev 60 = 165，与这里的 147 不一致，**可能是数据版本不同，需要在官方仓库核实**。56 个场景意味着 1 个场景约等于 1.79pp。
  - 训练数据：282 条轨迹，用 REPLACE 预算 5、3、1 收集，并经 reward=1.0 过滤。
  - Table 2（Qwen3.5-9B，SGC）：h 下 26.8；挂 h* 48.2；DeepAgents 19.6；Claude Code 10.7；**Harness-Zero 在 h 下 58.9**（比 base 高 32.1pp，比挂 h* 还高 10.7pp）。
  - Table 1（无训练，h / h* / (h,∅) / (h,K)）：DeepSeek-V4-Pro 75.0 / 91.1 / 76.8 / 89.3；GPT-5.6 Sol 96.4 / 94.6 / 94.6 / 96.4。在 AppWorld 上 agent-as-harness 没有超过 meta-harness（89.3<91.1，96.4>94.6，互有胜负）。
  - AppWorld 的 h*（Table 5）：skill `appworld-workflow`（严格参数、按 app 认证、完整分页、修改后回读、明确区分动作与回答）；middleware `bootstrap_instruction`、`failure_recovery_instruction`、`context_guard`、`submit_gate`；memory 槽位关闭。K 有 6 个组件（Table 7）。
  - 行为恢复率（Table 9，4 个 pattern）：完整分页 21/53（40%）、修改后回读 6/12（50%）、不重复失败调用 22/31（71%）、动作与回答的选择 24/33（73%）。AppWorld 的平均恢复率明显低于其它两个领域。
  - 消融（Table 3）**只在 USPTO 上做**，AppWorld 没有对应消融。
- 关键结果（全局）：
  - Table 1：(h,K) 平均 81.1，h* 78.1，h 68.6，(h,∅) 69.2。空 K 的审查几乎没有增益。
  - Table 2：宏平均 23.3 → 44.3（h* 为 41.7）。USPTO 上 30.0 低于 h* 的 38.0，作者解释为深领域知识难以内化（Obs. 3）。
  - Table 3（USPTO，括号内为收集成功率 → SFT 后测试 pass@1）：teacher 在 h 下的轨迹 52.0 → 12.0；teacher 在 h* 下 62.0 → **3.0**；学生在 h* 下 39.4 → 12.0；空 K 审查 44.2 → 11.0；**oracle 答案审查 98.6 → 15.0**；Harness-Zero（K）59.4 → **30.0**。作者结论："Collection success therefore does not predict distillation value."
  - 附录 F：harnessing agent 能力不足时有害。Qwen3.6-35B-A3B 自审时 (h,K) 36.0，低于 h* 的 48.0，替换率达 66.0%。审查使 USPTO 单条轨迹耗时增加 2.4×（237.2s vs 100.1s）。
- 局限：
  - 作者承认：依赖强 harnessing 模型；每步都审查，成本高；SFT 难以内化深领域知识；context management 类机制无法表达为学生回复；未来可做选择性审查和更细粒度的干预（token 插入、latent steering），以及利用被拒绝/被接受的回复对做偏好学习（§5、附录 F）。
  - 我看到的：(1) 替换回复是 teacher 写的 token，只是伪装成学生的口吻，严格说是 off-policy 的教师示范，不是学生自己产生的正确动作；(2) h* 和 K 是一次性构建的，没有"SFT 后重新诊断"的多轮循环；(3) 选择 K 的依据仍是 h* 下的执行成功率，而 Table 3 恰好说明这个信号与蒸馏价值不一致，作者没有提出替代的选择准则；(4) 各条件之间没有对齐 teacher 调用和 token 预算；(5) 单 seed、单次运行，AppWorld 只有 56 个场景，结果的统计显著性无从判断。
- 与 LAHE 的关系：
  - 覆盖组件：
    - **F2S 转换：高**。在 h 的动作空间里构造替换；隐私字符串过滤；审查者视角 reasoning 的 loss mask；π_H 不得接触隐藏答案和 verifier。这些与 F2S"剔除依赖隐藏信息的样本"基本重合。
    - **H_serve 迁移评测：高**。部署时去掉所有训练期支架，在固定极简 h 下评测，正是 Δ_transfer 的设定。
    - **LOHI：中**。都是在学生真实轨迹的当前状态上实时干预，也有"可恢复错误交给学生自己修"的规则。但干预只有 PASS/REPLACE 两档，没有"无提示 / 约束类别 / 机制提示 / 完整答案"这样的分级，也没有"给提示后让学生重试"的通道。
    - **VALU：低**。没有任何学习价值估计，但 Table 3 为 VALU 提供了最强的经验动机。
    - **协同循环：低**。只做一轮。
  - LAHE 剩余的差异空间：
    1. 用 −g_Rᵀg_H 在原子干预层面选择 K 的组件、REPLACE 策略和反馈粒度，替代"h* 下成功率"这个已被证明不可靠的信号；
    2. LOHI 让**学生自己**在提示下产生正确动作，再经 F2S 去掉提示，这样监督 token 来自学生分布，可以和 Harness-Zero 的 teacher 替换做受控比较（同一状态、同一预算）；
    3. 多轮循环中每轮重算 g_R，干预随学生变化；
    4. 不依赖 GPT-5.6 级别的 harnessing agent，程序化或模板化的提示也能实现 LOHI 的前两档粒度。
  - 可借用：
    - 整套审查 prompt（Prompt 1）；
    - h*→K 的组件映射表（Table 6），可作为"干预能否转换成 H_serve 合法监督"的判定规则；
    - 隐私过滤和视角 mask 规则（附录 D）；
    - 行为 pattern 检测器加恢复率的评测方法（§4.5、附录 G），可用作 Δ_transfer 之外的机制性指标；
    - 开源代码，含 AppWorld 的 Harbor 适配。
  - 是否作为 baseline：**必须作为主 baseline，而且是最强的那个**。实现方式：用其开源代码，在 AppWorld 上用 Qwen3-4B，以同一个 GEPA 进化出的 h* 构造 K，与 LAHE 对齐 SFT 样本数和 token 数、teacher 调用次数、REPLACE 预算，部署时都在 H_serve 下评测。可以同时复现 Table 3 中的"oracle 答案审查"和"空 K"两个对照，它们对应 LOHI 的"完整答案"和"无提示"两档。
- 原文关键句："Collection success therefore does not predict distillation value. Oracle access encourages non-generalizable shortcut corrections."（§4.4 Obs. 5）；"The harnessing agent cannot run this check privately … Otherwise the behavior patterns behind this middleware cannot be internalized."（附录 B.2）

---

## [2407.18901] AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents（AppWorld，环境论文）
- 基本信息：2024-07-26（ACL 2024）/ Stony Brook University、Allen Institute for AI、Saarland University / 代码 https://github.com/stonybrooknlp/appworld
- 问题与动机：已有的工具使用 benchmark 只需要 1–4 次线性 API 调用，而且靠与参考解比较（LLM 或人工）来评测，无法覆盖"多种合法解法"和"附带破坏"。AppWorld 提供一个可控的 app 模拟世界，任务需要写带控制流的代码，并根据交互结果迭代。
- 环境规模（§2）：
  - 9 个 app：Gmail、Venmo、Amazon、Spotify、Todoist、SimpleNote、Splitwise、FileSystem、Phone；另有 2 个辅助 app：ApiDocs（交互式查文档）、Supervisor（任务委托人的地址、支付卡、各账号密码，以及 `complete_task`）。
  - **457 个 API**（平均每个 app 约 50 个），共 1,470 个参数；API 实现约 26K 行代码。
  - 101 张表、726 列；Base DB 约 370K 行（附录 D 写的是 360K），模拟 106 个虚构用户（年龄 19–60，彼此有室友、同事、家人等关系）。Engine 共 60K 行代码。
  - 1,780 个 API 单元测试，覆盖率 98%（附录 I）。
- 任务划分与数量（§3.4）：
  - 250 个场景（scenario）× 每个 3 个任务 = **750 个任务**。划分为 **Train 105 / Dev 60 / Test-N 168 / Test-C 417**。
  - Test-C 包含所有至少用到一个未见 app（Amazon 或 Gmail）API 的任务；其余任务随机分到 Train、Dev、Test-N，三者同分布。作者把 Test-C 作为主要目标，Test-N 作为中间目标。
  - Table 2（avg|max）：Test-N*（Train+Dev+Test-N）的 app 数 1.5|3、唯一 API 数 8.2|17、API 调用数 42.5|244、参考解行数 41.3|134、测试数 5.9|19、难度 1.9|3。Test-C 分别为 2.0|6、10.5|26、46.8|649、56.9|128、8.0|24、2.3|3。
  - 15% 是 QA 任务，有 ground-truth answer 字段；其余任务的 answer 为 null。86% 的任务需要一组独特的 API，覆盖 52 种 app 组合。
  - 每个场景由一个 Task Generator 生成，包含 Setup、Evaluation、Validation Solution 三个程序。任务被设计成满足四个性质：可解（well-defined）、有干扰项（distractors）、有现实障碍（hurdles，例如默认卡已过期）、同一场景内的任务构成对比集（contrast set）。
- 状态验证方式（§3.2、附录 D）：
  - 只看最终数据库状态，不看过程。计算起始状态与结束状态的差异 D^Δ（哪些表、哪些行增删改、哪些列变化）。
  - 判定条件：C^expect ⊆ D^Δ ⊆ C^expect ∪ C^allow。也就是期望的改动必须都发生，除了允许的改动之外不能有其它改动，后者用来检测附带破坏。
  - 每个判定写成一组单元测试断言，每条断言配一句自然语言描述（脚注 16："future work may use to simulate giving precise human feedback"）。Listing 3 的例子："assert model changes match spotify.MusicPlayer"、"assert music_player … is in the playing state"等。
  - 用逐行 record_hash 加表级计数器实现快速 diff；评测平均每题 <0.6s，加载任务平均 <0.5s（MacBook Pro）。
  - 每个任务都有 Validation Solution（gold 解）并通过端到端测试，以保证可解。但 **gold 解使用了关于数据和 Setup 的内部知识**（例如按已知格式写正则提取锻炼时长，见 §3.3 脚注 17）。
- 评测指标：
  - **TGC**（Task Goal Completion）：通过全部测试的任务所占百分比。
  - **SGC**（Scenario Goal Completion）：场景内全部任务都通过的场景所占百分比，是一种一致性指标。
  - 论文中 TGC 到 SGC 下降 30–50%。
- 已知基线（Table 3，TGC|SGC，Test-N / Test-C，greedy 解码）：
  - GPT-4o：ReAct 48.8|32.1 / 30.2|13.0；PlanExec 44.6|23.2 / 19.7|7.9；FullCodeRefl 33.9|26.8 / 19.2|12.2；IPFunCall 32.1|16.1 / 18.0|10.1。
  - GPT-4 Turbo：ReAct 26.8|12.5 / 17.5|5.8；PlanExec 32.7|16.1 / 11.0|3.6；FullCodeRefl 25.6|19.6 / 12.5|7.2；IPFunCall 30.4|21.4 / 14.6|9.3。
  - LLaMA3-70B：ReAct 20.8|8.9 / 3.4|0.0；PlanExec 8.9|1.8 / 2.4|0.7；FullCodeRefl 24.4|17.9 / 7.0|4.3。
  - DeepSeek-Coder-33B：ReAct 7.1|1.8 / 2.9|0.7；PlanExec 1.8|0.0 / 0.7|0.0；FullCodeRefl 13.1|8.9 / 5.8|2.9。
  - CodeAct（Mistral-7B）和 ToolLLaMA 全部为 0。
  - Oracle API：GPT-4o ReAct 54.8 / 35.2 TGC，说明 API 检索不是主要瓶颈。GPT-4 在 Test-N 上 ReAct 32.1|14.3（Table 7）。
  - 设置：ReAct 最多 100 次 LLM 调用；观察截断阈值为 20,000 字符（保留最近两步的输出，更早的替换为 [NOT SHOWN FOR BREVITY]）；GPT-4o ReAct 约 $0.7/题，全部实验约 $10K（附录 E）。
  - 失败类型（§4.3）：不交互而直接臆造信息、误用 API 或臆造字段、只部分遵循指令、常识错误、忘记状态导致重复工作。
- 局限：作者承认只支持 API 不支持 UI、只覆盖单 assistant 任务、**任务数量不足以训练模型**（§7，建议用 bootstrapping 或 self-instruct 扩充）；任务由北美和欧洲作者设计。作者要求不要在网上公开测试解，并在代码和数据中加入 canary string（附录 K）。
- 对 LAHE 有用的环境特性：
  - **配对重放**：
    - 每个任务的起始状态是固定的（Task DB 加 freezegun 冻结时间），可以重复重置，保证"identical conditions for different runs"（§2.2）。
    - 执行 shell 基于 IPython，是有状态的。
    - 我的推断：要回到第 t 步的失败状态，最稳的做法是从起始状态逐格重新执行已记录的前缀代码，而不是重新采样 LLM。因为 DB 和时间都确定，同一前缀应能复现同一状态，但需要自行验证随机性来源（例如 API 内部是否有随机数）。
    - **论文 v1 没有提到中途 save/load 状态的接口**。spec 中写的 `save_state/load_state` 来自官方仓库，需单独核实其对 DB、IPython 变量、消息历史的覆盖范围。
  - **F2S 的信息边界很清楚**：
    - H_serve 下合法的信息：任务指令、ApiDocs、Supervisor app、执行输出和报错。
    - 非法的信息：Evaluation Data（private_data，例如期望的 song_ids）、单元测试结果、gold 解（含内部知识）。
    - 因此 LOHI 的"完整答案"档如果直接用 gold 解或 private_data，转换后必然泄漏，必须剔除。
  - **LOHI 的"约束类别"粒度现成可用**：每条测试断言自带一句自然语言描述，失败的断言（例如"不得修改除 X 以外的表"）可以直接作为分级反馈的素材。但它属于 verifier 信息，只能在训练期使用，不能进入监督样本。
  - **附带破坏检测**（D^Δ ⊆ C^expect ∪ C^allow）可以用来约束干预的安全性：被推着"做对"的动作不能顺带破坏其它状态。
  - **数据稀缺**：可训练的任务只有 Train+Dev 共 165 个（55 个场景）。VALU 的独立参考任务、干预任务、选择用的验证集必须**按场景切分**，否则同场景三个任务之间会互相泄漏。只用 Test-N 的 56 个场景算 SGC，噪声较大（1 个场景 ≈ 1.79pp）。
  - 同一场景内的任务构成对比集，适合检验 SFT 学到的是可迁移行为，还是对特定实例的记忆。
- 是否作为 baseline：这是环境论文，不作为方法 baseline。论文中的 ReAct（GPT-4o 在 Test-N 上 TGC 48.8）可作为 H_serve 的候选；spec 中提到的 Simplified ReAct Code Agent 来自官方仓库，论文 v1 里没有。
- 原文关键句："We use two key metrics: Task Goal Completion (TGC), the percentage tasks for which the agent passed all evaluation tests, and Scenario Goal Completion (SGC), the percentage of task scenarios for which the agent passed all evaluation tests for all tasks from that scenario."（§3.2）；"… a carefully crafted benchmarking dataset, albeit with not enough instances for training models."（§7）

---

## 本组小结

### 对 LAHE 创新性的威胁（按严重程度排序）
1. **Harness-Zero（严重）**。它已经完整提出了"训练期 Harness 指导 → 转换成固定目标 Harness 下合法的监督 → SFT → 部署时去掉支架"，而且实验就在 AppWorld 上：Qwen3.5-9B 的 SGC 从 26.8 提到 58.9。LAHE 的 H_serve 迁移评测框架和 F2S 转换的基本思想（动作空间对齐、隐私过滤、视角 mask）**都不能再作为新意**。
   - LAHE 仍然成立的差异有三点：(a) 按学习价值（VALU）选择干预；(b) 由学生自己产生正确动作（LOHI 的分级反馈加重试），而不是由 teacher 写替换；(c) 多轮循环中每轮重新诊断。
   - 需要注意，(b) 的优势目前没有证据，需要实验证明"学生自己写的正确动作"比"teacher 写的伪学生替换"更有利于学习。
2. **WHALE（中）**。交替优化、预算对齐的单组件基线、调度分析都做得比较扎实，代码开源。它没有做迁移评测，所以不会直接威胁 Δ_transfer 这条主线。但审稿人会要求 LAHE 与 WHALE 在相同 rollout 预算下比较，而且要给出"WHALE 的 θ 放回 H_serve"这个结果。
3. **Co-Harness（低到中）**。交替循环与 LAHE 的外环相同，但实验设计薄弱：任务来源不明，没有在去掉 Harness 后评测，只做了 TIR 数学。它主要占据了"协同进化"这个叙事，在方法上对 LAHE 威胁不大。

### LAHE 最值得借用的东西
- **Harness-Zero Table 3 的结论"collection success does not predict distillation value"**：oracle 答案审查的收集成功率为 98.6%，SFT 后只有 15%；K 审查的收集成功率为 59.4%，SFT 后为 30%。这是 VALU 动机最直接的外部证据，应在 LAHE 中引用并在 AppWorld 上复现。
- Harness-Zero 的 h*→K 组件映射（Table 6）、审查 prompt、隐私过滤与视角 mask 规则：可直接作为 F2S 的工程实现和合法性判定规则。
- Harness-Zero 的行为 pattern 检测器加恢复率：可作为 Δ_transfer 之外的机制性指标，用来回答"学到的是哪种行为"。
- WHALE 的预算对齐协议（单组件基线预算 = 联合方法累计预算，proposer 开销单独报告），以及"小步交替优于一次跑满"和"noisy / over-optimized 两端"的结论。
- Co-Harness 的结构化归因 schema 和 δ_in/δ_out 验收规则：可作为原子干预的提案格式和安全约束。
- AppWorld 的可重置起始状态（DB + 冻结时间）、状态 diff 评测、每条断言自带的自然语言描述：分别支撑配对重放、附带破坏检测和"约束类别"粒度的反馈。

### 发现的 LAHE 方法或理论缺陷
1. **AppWorld 训练数据太少，统计功效不够**。Train+Dev 只有 165 个任务（55 个场景），Harness-Zero 合并后只有 147 个。g_R 的独立参考任务、干预任务、选择用的验证集还要再按场景切分，每份只剩十几个场景。对 Qwen3-4B 来说，基础成功率可能很低（Qwen3.5-9B 在 h 下 SGC 才 26.8），REINFORCE 估计的 g_R 会非常稀疏、方差很大。WHALE 的 noisy extreme（每题 1 条 rollout、256 题就会选中偶然虚高的候选）说明，这种规模下的排序信号可能不可靠。建议在计划里写明每个参考任务的 rollout 数、g_R 方差估计和多 seed 的要求。
2. **"完整答案"档在 AppWorld 上与 F2S 有冲突**。gold 解使用内部知识，private_data 属于 verifier 信息，这一档基本不可能转换成 H_serve 下的合法监督。Harness-Zero 的 oracle 对照还表明，即使不泄漏，这类监督也会诱导捷径（SFT 后 15%，只比 base 高 3pp）。建议把这一档改成"对照组"，或者明确它只用于估计上界。
3. **F2S 存在提示残留的风险**。学生在收到提示后做对，它的 reasoning 很可能引用提示内容（例如"根据提示，我应该分页"）。这和 Harness-Zero 的审查者视角泄漏是同一个问题。需要借用它的模式过滤和 loss mask，并报告被 mask 或丢弃的比例。否则模型在 H_serve 下会学到"等待提示"之类的伪行为。
4. **一阶近似与"内化"之间有错位**。Harness-Zero 的 AppWorld 行为恢复率只有 40–73%（完整分页仅 40%），说明某些行为两个 epoch 的 SFT 也学不会。VALU 估计的是单步 SGD 的局部收益，很可能高估"梯度方向对齐但需要大量样本才能学会"的干预。建议把 VALU 排序与"几步 SFT 后的真实收益"做秩相关检验，这就是 spec 中的 RQ2，应作为 Phase 2 的硬性门槛。
5. **干预空间要预先限定为"可内化"的类型**。WHALE 在 SearchQA 上的大部分增益来自 Harness 改写 query 和检索参数，这类编辑无法转成学生动作。LAHE 的 GEPA/Meta-Agent 如果不加约束，会提出大量这种"只在执行期有效"的编辑。建议用 Harness-Zero 的 Table 6 映射作为白名单：每个原子干预都必须声明它对应的 H_serve 合法动作。
6. **配对重放的前提需要核实**。AppWorld 论文只保证起始状态可重置，中途状态的 save/load 是否同时覆盖 DB、IPython 变量和消息历史，需要到官方仓库核实。最稳的方案是"重置后重新执行已记录的前缀代码"。
7. 补充说明：官方仓库中的 Simplified ReAct Code Agent 不在 AppWorld 论文 v1 里（论文只有 ReAct/PlanExec/FullCodeRefl/IPFunCall），把它作为 H_serve 时需要以仓库版本为准，并锁定 SHA。
