# g1 核心协同进化组精读笔记（Yu et al. / HarnessAdapt-RL / HarnessRL / CoTrace）

> 精读日期 2026-11-05。数字均来自原文并标注出处；"我看到的"为阅读者判断，不是原文结论。

## [2609.09134] Co-Evolving Harnesses and Models: On-Policy Correction Helps Weaker Models Catch Up Where Imitation Fails（Yu et al.）
- 基本信息：2026-09-08 / Salesforce AI / 文中未给代码链接（harness 优化沿用 Yang et al. 2026 的代码库）
- 问题与动机：先用弱模型进化 harness（h*），再用强专家在 h* 下的轨迹教弱模型，看起来是自然的顺序配方。作者发现这样做会全面退化，于是要回答：harness 已为某个模型专门进化后，权重更新怎样才能叠加上去而不破坏已有收益。
- 方法：
  1. Harness 进化：沿用 Yang et al. 的 GEPA 式搜索。执行模型 = 弱学生（qwen3-coder-30b-a3b / gemma-4-26b-a4b），反思模型 = gemini-3.1-pro-preview；主要改 system prompt，也可增删 tool/hook。**候选接受规则**：每轮在一个 minibatch 上反思并提一个编辑，只在该 minibatch 上提升才保留并进入 Pareto 池；每任务 3 个随机种子、预算 $20、单 rollout 限时 600s；最终取验证分最高的候选作 h*，并列取最早迭代（App. A）。
  2. 对照配方 SFT-imit：收集 h* 下得分 1.0 的轨迹（先 Gemini 专家，再学生自己的成功轨迹），转成学生 chat 格式直接 LoRA-SFT（App. B）。
  3. 主方法 SFT-corr（on-policy expert correction），由一个"自驱 MLE agent"端到端自动执行：从学生自己在 h* 下的 rollout 出发，自动定位每条失败 rollout 中出错的那一个 turn；把任务说明、截至该 turn 的学生轨迹、**失败的那个 checkpoint** 交给专家，专家只重写这一 turn（一句纠正后的策略 + 纠正后的 tool call），前后步骤原样保留；每个 turn 采 N=3 个候选，由 quality judge 选最好的一个（App. B）。
  4. **训练数据构造**：约 500 行，其中约 400 行就地纠错样本，约 50 行学生自己的成功轨迹，后者优先选"部分 rollout 通过、部分不通过"的能力边界样本（App. B）。
  5. 诊断：LLM-as-judge 按 Yang et al. 的六类失败本体（0 其他 / 1 工具 / 2 指令遵循 / 3 隐性知识 / 4 长上下文 / 5 规划）给每条失败 rollout 归类；同一分类器还扫描每个进化 harness 组件的采用率（Table 2/3, App. C）。
- 实验设置：Yang et al. 的 7 个企业任务（考勤薪资审计、预算审批、库存告警、IoT 异常检测、Playwright 浏览器、网站管理、代码重构）。学生 Qwen3-Coder-30B-A3B（3B 激活）；复现用 Gemma-4-26B-A4B，但只在 Webarena 一个任务上做；专家 Gemini-3.1-pro-preview。LoRA rank 16 或 64（**取较好者报告**），2 epoch，lr 1e-4，有效 batch 8，序列 49,152（截断 >5% 时用 98,304），单次训练 <1 小时（2×H200 推理）。test split 保持 held-out，报告 3 次运行均值；模仿组为 3 个训练种子（0/101/202）均值。
- 关键结果（Table 1, p5）：
  - Harness 进化：学生 29.2% → 78.0%（+48.8）；专家在同一 h* 下 84.4% → 93.6%（+9.2），说明为弱模型进化的 harness 能向上迁移。
  - SFT-imit 在 h* 下：78.0 → 63.1（−14.9），7 个任务全部下降，从 −4.2（异常检测）到 −29.9（薪资审计）。同一配方在 h0 下：29.2 → 35.5（+6.3）。
  - Gemma 复现（§3.3.2）：h0 46.7 → h* 55.6；模仿后 41.1，比 h* 低 14.5，比 h0 还低 5.6。
  - 失败构成（Table 3, p6）：h* 下模仿后"规划缺陷"占失败比例 1.1% → 14.6%，"隐性知识"46.2% → 44.5%；SFT-corr 下规划 1.8%、知识 43.2%，总失败率 28.9% → 26.8%。模仿后"领域计算配方"组件使用率 30.8% → 76.1%（Table 2）。即知识学到了、scaffold 用得更多，坏的是规划节奏与 harness 的适配。
  - SFT-corr 在 h* 下：78.0 → 79.7（+1.7），5/7 任务上升（网站管理 +5.6 最大），另 2 个在噪声内（−0.6、−0.4）（Table 1 row 7, §3.4）。
- 局限：
  - 作者承认：未完全追上专家，归因于轻量 LoRA；future work 计划做 RL + on-policy 专家指导，以及"让 harness 进化知道模型之后会被微调"（§4）。
  - 我看到的：(a) **训练和评测都在同一个 h* 下**，SFT-corr 没有在 h0 或任何其他固定 harness 下测，因此分不清是"模型能力提升"还是"模型–harness 适配提升"；(b) SFT-corr 的 +1.7 与 SEM（±0.67~±0.97）同一量级，没有显著性检验，也没说明 SFT-corr 用了几个训练种子；(c) **没有预算对照**：模仿组数据量未报告，纠错组约 500 行，两者的 token 数和教师调用数都未对齐；(d) LoRA rank 按"best scores"挑选，有用测试集选配置的风险；(e) 纠错时专家能看到"失败的 checkpoint"（评分器信息），重写的 turn 可能带入部署时拿不到的信息，文中没有过滤；(f) Gemma 只测一个任务；(g) 失败分类完全依赖 LLM judge，没有人工一致性检验。
- 与 LAHE 的关系：
  - 覆盖组件：**F2S 转换（中-高）**：就地重写单个失败 turn、保留学生其余轨迹，本质是"把教师反馈变成学生自己轨迹上的监督"，目标与 F2S 一致，但不检查信息合法性。**LOHI（中）**：相当于只取"完整答案"一档、只在失败 turn 上干预，没有反馈粒度、恢复委托、观察呈现的受控变化。**协同进化循环（中）**：Figure 1 画了循环，但实验只做了一轮 harness → model，没有第二轮 harness 重进化。**H_serve 迁移评测（低）**：只在训练用的 h* 下评测。**VALU / 预算公平对照**：无。
  - 差异空间：(1) LAHE 决定"给多少帮助"（粒度、恢复委托），Yu 固定为专家直接给正确动作；(2) LAHE 用 g_R 估计每种干预的学习价值来引导 harness 编辑，Yu 的 harness 进化完全不看后续学习效果，作者自己把这一点列为 future work；(3) F2S 的合法性过滤（剔除依赖评分器或隐藏信息的样本）Yu 没有；(4) 部署 harness 固定且与训练 harness 不同的评测 Yu 没有。
  - 可借用：失败 turn 定位 + 单 turn 重写 + N=3 judge 选优的流水线；"约 400 纠错 + 约 50 能力边界成功样本"的配比；用失败本体对比训练前后"规划缺陷 vs 知识缺陷"占比，作为"训练是否破坏 harness 适配"的诊断指标；Table 2 式的 harness 组件采用率扫描。
  - 是否作 baseline：**必须**。实现：在 AppWorld 上取同一学生的失败 rollout，LLM 定位失败 turn，教师重写该 turn（N=3 + judge），混入边界成功样本，固定行数和 token 后 LoRA-SFT，教师调用预算与 LAHE 相同。另加"完整专家轨迹模仿"作负对照；若能复现退化，可直接作 LAHE 的动机实验，也可用来检验 VALU 能否给已知有害的数据打负分。
- 原文关键句：
  - "the teaching signal is only useful when it respects the fit between the model and the harness it operates on." (§4, p7)
  - "We also want to make harness evolution aware that the model will later be fine-tuned, so the two arms can be jointly optimized rather than run in sequence." (§4, p7)

## [2610.28069] Training the Whole Agent, Not Just the Model（HarnessAdapt-RL）
- 基本信息：2026-10-20 / 浙江大学、LIGHTSPEED、独立研究者 / 代码 github.com/lingxiaotang/HarnessAdapt-RL（含模型权重、H2、训练代码和数据）
- 问题与动机：编码 agent 的 RL 一般固定 harness。训练轨迹会暴露两类问题：错误的修复策略，以及跨任务重复出现的交互问题，而且这些问题随策略变化。作者要回答三件事：怎样设计对策略学习有用的 skill；怎样随策略变化设计和选择 tool/hook；部署时保留哪些组件。
- 方法：
  1. 形式化：harness 记为 (H, s)，H = (H0, T, K)（基础 mini-swe-agent + 新增工具 + 运行时 hook），s 是只在训练期提供的 skill。部署 agent = (θ_T, H_T)，评测 J(θ,H) = E_x E_{τ~P(·|x,θ,H,∅)}[R(τ)]，**评测时 s = ∅**（Eq. 1, §2）。
  2. 机制级 skill（§3.1, App. A.2）：每个被辅助任务先采 4 条"准备 rollout"；冻结教师 GLM-5.3-Flash 比较其中 2 条（优先一成一败，全成或全败时用两成或两败），写出"Applies when / Wrong approach / Better approach"三字段 skill，去掉仓库名、路径、符号、代码和 diff；平均约 100 词，最长 154。泄漏筛查不过就重生成，最多 3 次，仍不过则该任务不给 skill。教师看不到仓库、隐藏测试和评分器产物（Table 4）。对照两种变体：Skill-Hint（点名文件、函数、变量并给出具体修改）和 Skill-Bank（跨任务汇总 ≤10 条、≤1000 词的通用流程）。第二个 epoch 的 skill 重新生成。
  3. Tool/hook 进化（§3.2, App. B.2）：另一个教师 GPT-5.6 Sol（经 Codex）读该轮全部准备轨迹、当前 harness 和历史提案结果，一次调用完成诊断、设计、实现一个候选 bundle，或返回 no_change。提示词把目标写成 pass_rate(候选) ≥ pass_rate(当前) 且 trainable_ratio(候选) ≥ trainable_ratio(当前)，至少一个严格（Fig. 17）。比较前先做格式、schema、模块加载和 smoke test，提案以外的组件必须字节级不变。
  4. **候选接受规则**（§3.3, App. B.2）：候选与当前 harness 用同一策略、同一 46 任务批、同样 skill、同样预算，各跑 4 rollout/任务（每侧 184 条新 rollout），计算 pass rate 和 trainable rate；**两者都不下降且至少一个严格上升才接受**，两者都不变则拒绝。trainable rate = 去掉截断 rollout 后、所在组仍有成有败的 rollout 数 / 全部采样 rollout 数（全成组、全败组、未知奖励都留在分母不进分子）。作者明说这不是显著性检验。对比 rollout 用完即弃，不进训练。被拒提案的组件以后可以再提。
  5. 训练数据：GRPO（slime 实现），0/1 奖励；用选定 harness，对被辅助任务在上下文里放 skill，**采新 rollout** 训练；**只对策略生成的 token 算 loss，skill 文本、hook 消息、工具输出都被 mask，但仍留在上下文中**；准备 rollout 只用于生成 skill 和 harness 提案，不进优化（App. B.1）。每个 epoch 开头最多 5 轮 harness 进化，之后该 epoch 内 harness 固定；第二个 epoch 用更新后的策略轨迹把 H1 继续进化成 H2。
- 实验设置：训练池取 R2E-Gym-Lite 训练集（4,578 任务）中去掉 pass@4=100% 后随机 1,058 个，与三个评测集去重无重叠；第一 epoch 辅助全部任务，第二 epoch 只辅助固定的 512 任务子集。策略 Qwen3.5-9B；2 epoch × 23 次更新 × 46 任务；GRPO 每任务 8 rollout，其他配置 4 rollout；lr 1e-6 常数，KL 0，clip 0.2/0.28；训练 64K 上下文 / 60 turn，评测 128K / 150 turn，温度 1.0；8 GPU。评测 SWE-bench Verified / Multilingual / Pro 的 pass@1，每个 checkpoint 评 3 次取均值，配对 bootstrap 95% CI。基线：Base、GRPO、OpenHands-GRPO（人工 harness）、三种 skill 变体（都用 H0）、Pre-Evolved（固定基础策略先搜 harness 再训练）、H1+Mechanism（第二 epoch 不再进化）、Frozen-H1 / Frozen-H2 复用。
- 关键结果：
  - Table 1（p6，全部无 skill、各自用部署 harness）：GRPO 47.8/24.7/33.3，平均 35.3；HarnessAdapt-RL 57.6/37.3/39.7，平均 44.9，比 GRPO 高 9.8/12.6/6.4 点；OpenHands-GRPO 平均 39.0；Skill-Mechanism 38.3，Skill-Hint 32.7，Skill-Bank 34.1；Pre-Evolved 41.7；H1+Mechanism 41.9。
  - **固定 harness 评测（Table 2 p8，Table 10 p21）**：两种策略都去掉 skill，分别在 H0 和 H2 下评测。HarnessAdapt-RL 在 H0 下 52.8/29.6/35.0；Skill-Mechanism（只在 H0 下训练）在 H0 下 52.2/28.0/34.6。**二者在 H0 下的差为 +0.7 [−0.9, +2.3]（pooled，不显著）**，在 H2 下为 +3.3 [+1.4, +5.1]。把 H2 换回 H0，HarnessAdapt-RL 掉 4.8/7.7/4.7 点。也就是说，tool/hook 进化的收益主要落在（模型, H2）这一对上，在固定的 H0 下几乎没有额外的模型能力迁移；H0 下相对 GRPO 的收益主要来自机制级 skill（Skill-Mechanism − GRPO = +2.8 [+1.0, +4.6]）。
  - Skill 分析（§4.3, App. C.1/C.2）：组内有成有败的组占比 Skill-Mechanism 46.5%、Skill-Hint 39.0%、GRPO 41.4%（GRPO 组大小 8，不可直接比）；Skill-Hint 全成组 27.5%；Skill-Hint 轨迹 token 比 GRPO 少 40.8%，Mechanism 少 14.5%。Skill-Gated（只给 4 次准备都失败的任务、由两条失败轨迹生成）Verified 47.2，比 Skill-Mechanism 低 5.0 [−8.0, −2.1]（Table 10），作者承认这里同时改了覆盖范围和生成证据，无法分离。
  - 进化记录（Table 15 p26）：9 个候选接受 6 个。被拒的例子：semantic_review hook 使 pass rate +2.7% 但 trainable rate −7.0%；后来与 view_diff 合并成新提案，+6.6%/+7.8%，被接受。
  - 重进化与复用：HarnessAdapt-RL − H1+Mechanism = +2.6 [+0.9, +4.3]（pooled）；Frozen-H2+Mechanism 与 HarnessAdapt-RL 每个基准差 ≤1.0 点，比 Pre-Evolved 高 1.6/5.3/1.9（§4.6）。
  - 预算（Table 13 p24）：总 rollout GRPO 16,928（全部用于训练）；HarnessAdapt-RL 18,056 = 训练 8,464 + 准备 6,280 + 对比 3,312；另有 1,570 次 skill 生成请求和 10 次 harness 教师调用，教师 token 未统计。
- 局限：
  - 作者承认：只做软件修复、单一 9B 模型；每个配置只训练 1 次，3 次重复只是对同一 checkpoint 评测，CI 不反映训练种子方差；接受规则不是显著性检验，rollout 噪声和反复搜索会影响保留哪些改动。
  - 我看到的：(a) rollout 数不等于计算量（轨迹长度差异大），教师算力没有入账，"GRPO 给双倍训练 rollout"只是粗略对齐；(b) skill 留在上下文里、只 mask loss，训练时策略看到的条件与部署（无 skill）不同，作者没有处理这个差异，只靠"去掉后仍有效"的经验结果；(c) 接受规则在 184 条 rollout 上比较相对变化（如 +3.2%），在这个样本量下很多被接受的提升可能落在噪声内。
- 与 LAHE 的关系：
  - 覆盖组件：**LOHI 反馈粒度（高）**：Skill-Hint / Skill-Mechanism / Skill-Bank 就是"接近完整答案 / 机制提示 / 通用流程"三档，部署时都移除、在固定 H0 下比较，结论是机制级最好。这覆盖了 LAHE RQ1 的一大部分。**候选接受规则（高）**：pass + trainable rate 的 Pareto 规则已经把"训练可用性"放进选择。**H_serve 迁移评测（中-高）**：Table 2 的 2×2（策略 × {H0, H2}）就是 LAHE 想做的固定部署 harness 分解。**协同进化循环（高）**。**VALU（低）**：没有任何梯度或学习价值估计。**F2S（低）**：不做转换，带 skill 上下文直接 RL。**预算对照（中）**。
  - 差异空间：(1) 选择信号：trainable rate 只看"组内有没有奖励差"，不看这些梯度是否指向 H_serve 下的奖励提升；VALU 的 −g_Rᵀg_H 有方向。HarnessAdapt-RL 自己的数据就支持这个动机：按 pass/trainable rate 选出的 tool/hook 在 H0 下没有显著的模型增益（+0.7 [−0.9, +2.3]）。(2) 干预点：skill 是任务级、rollout 开始前一次性给出；LOHI 在具体失败状态上逐步控制粒度和恢复委托。(3) F2S：LAHE 把"提示后做对"的动作改写成 H_serve 下无提示的样本，HarnessAdapt-RL 保留提示上下文。(4) 训练范式：SFT + AppWorld vs GRPO + SWE。
  - 可借用：trainable rate 的精确定义和"两率均不降"规则；机制级 skill 提示词（App. D.1, Fig. 10–14）可直接作 LOHI 的"机制提示"档；泄漏筛查 + 最多重生成 3 次；Table 2 的 2×2 评测和"H2 增益之差"的配对 bootstrap；rollout 记账表（Table 6/13）。
  - 是否作 baseline：**必须，至少两个**。B4：用 pass rate + trainable rate Pareto 规则选 harness 编辑；SFT 下 trainable 需要重新定义（例如"验证成功且未截断"，或保留 GRPO 式 mixed 组定义），两种都应报告。另一个：Skill-Mechanism 风格的任务级机制提示，训练后移除，在 H_serve 下评测，作为 LOHI 的直接竞争者。
- 原文关键句：
  - "These rates are empirical fractions from the finite comparison rollouts; the acceptance rule does not test statistical significance." (§3.3, p4)
  - "Higher success during training does not necessarily lead to better performance after training." (§4.3, p6)

## [2610.26426] HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL（HarnessRL）
- 基本信息：2026-10-19 / 阿里巴巴 Token Hub、蒙特利尔大学 / Mila / 代码 github.com/Tongyi-ConvAI/Qwen-Character/tree/main/HarnessRL
- 问题与动机：rubric 奖励 RL 的奖励会随训练失效：blind（全低）和 saturated（全高）没有组内对比，spurious（能区分但与质量不符）给出误导信号。一次 GRPO 运行中 61.6% 的 response pair 属于这三类，其中 19.8% 排序方向相反（§1, Fig. 1）。原因是任务采样、探索、评价配置固定，不随策略变化。
- 方法：
  1. 训练期 harness H_t = (p_t, g_t, c_t)：任务采样权重（带重要性校正 u_t = 1/(N·p_t^i)，保持原目标期望不变）；rollout 指导字段 ⊆ {<criterion>, <reference>, <critique>}；带符号权重的 rubric，奖励 r = Σ_m λ_m s_m / Σ_m max(λ_m, 0)（§2.1, Eq. 1–2）。
  2. 记忆：每次任务抽取记一条（rollout 组 + 得分矩阵、rubric 历史、训练动态）；时间索引取同任务历史，语义索引按 criterion 嵌入余弦 ≥ 0.82 取 top-4 跨任务样例（Eq. 3）。
  3. Attributor 给每条 criterion 标 blind / saturated / spurious / agree 并路由到对应接口；proposer 每个接口提一个更新或 noop；**JIT critic 在冻结的当前策略上实测后才接受**；提案和接受分开调用，最多 B=3 轮"提案–批评"（Eq. 4）。
  4. **接受规则**（Eq. 5, §2.3）：Δc = r̄_t − r̄(Y_t, c̃)（针对 spurious 的 rubric 修改必须降低已记录组的分）；Δg = r̄(Ỹ_t, c_t) − r̄_t（用候选指导在冻结 θ_t 下重采一组）；Δw = 权重下降量 × 当前组均分。接受条件：方向正确；Δg、Δc 落在 **[ε_low, ε_high] 带内**；新建或改写的 criterion 必须在组内有变化；采样更新还要求前一条时间记录也判为 saturated。撤掉指导字段的条件是 Δg ≥ −ε_low。冷启动标定 rollout 带 [10.2, 28.0]、rubric 带 [3.1, 28.0]：下界 = 同任务独立组之间、同组重复评分的空变异 95 分位，上界 = 组内奖励极差中位数（§3）。Fig. 2 示例中 Δg = +31.7 > ε_high，被判"too strong"拒绝。
  5. 指导字段每个训练季度上限减一，训练结束时 g = ∅；评测贪心解码、无指导。
- 实验设置：自建 Rubric-Mix-10k（医疗 / 科学 / 写作 / 角色扮演 / 指令遵循 5 域，8,600 训练任务，每域 250 held-out 和 1 个 OOD 基准：MedQA、GPQA-Diamond、WritingBench、RoleBench、IFBench）。Qwen3.5-4B / 9B，GRPO 500 步，每步 512 任务 × 8 rollout，lr 1e-6，KL 0.001；每个配置 3 个种子；judge 和三个 evolver 角色都是冻结的 gemma-4-31B-it；分析用 oracle 为 Claude Sonnet 5（不进训练）。基线：GRPO；指导侧 RuscaRL、SkillRL；rubric 侧 EvoRubric、AMARIS；AMARIS++（三接口，但没有跨任务记忆和 critic）。各方法共享策略、judge、种子 rubric、解码和 500 步预算。
- 关键结果：
  - Table 2（p8）：4B ID 64.5 / OOD 49.8，比 AMARIS++ 高 3.0/2.8，比 GRPO 高 6.7/5.9；9B 69.5/57.3，比 AMARIS++ 高 2.9/3.1。相对 AMARIS++ 的 bootstrap CI：4B ID [2.4, 3.6]、OOD [2.0, 3.5]；种子标准差均 <1。
  - 消融（Table 3, p9）：去掉 critic 后 59.5/45.9；再去掉记忆 58.1/44.1，与 GRPO 差在 0.2 以内。增益大部分来自"带记忆的实测 critic"。
  - 指导侧方法在 ID 有收益但几乎不迁移到 OOD：RuscaRL 60.8/44.3、SkillRL 60.4/44.6，GRPO 57.8/43.9（§3.1）。作者归因于 scaffold 让策略去拟合固定的训练 rubric。
  - 训练动态（RQ2）：step 500 时 reward–oracle 一致率 48.9 vs GRPO 38.4；到 step 350 已有 86% 任务没有指导字段；rubric 更新回滚率 1.6%（AMARIS++ 18.2%）；有检索证据时 critic 接受率 71%，没有时 44%；人工核验标签 blind/saturated/spurious/agree 的支持率 97.0/98.0/86.0/90.0%。
  - 成本（RQ3, Fig. 5）：每 100 步 6.7 vs GRPO 4.3 cluster-hours（1.6×，其中 critic 1.2）；在 17.5 cluster-hours（含冷启动）同算力下 OOD：HarnessRL 49.8、AMARIS++ 46.9、GRPO 43.8；不做最佳 checkpoint 选择时 step 500 仍为 64.5/49.4。
- 局限：文中没有局限一节。我看到的：(a) 单轮生成，无工具、无多步环境，这里的"harness"是训练配置而非 agent 运行时，部署时没有可迁移的 harness 组件；(b) 主表按评测集挑最佳 checkpoint（作者补了 step-500 和同算力对照）；(c) in-domain 评测仍用训练 judge，只有 4 个 OOD 基准脱离训练 judge；(d) critic 的 Δg 衡量的是"冻结策略加上指导后即时奖励涨多少"，属于执行信号，不是参数更新后的效果；接受带是启发式，文中没有证明落在带内的指导学习价值更高。
- 与 LAHE 的关系：
  - 覆盖组件：**协同进化循环（高）**。**"在当前冻结学生上实测候选后再接受"（高）**，与 LAHE 的配对重放 + 每轮重新诊断思路相同。**LOHI（中）**：<criterion> / <reference> / <critique> 三字段大致对应约束类别 / 参考答案 / 上轮不足，有逐任务挂载和撤除，但以任务为单位，不在多步失败状态上干预，也没有恢复委托和观察呈现。**H_serve 迁移评测（中）**：评测去掉指导，相当于固定"无指导"部署配置，并有 OOD。**VALU（低-中）**：接受带上界防止"帮得太多"、下界排除噪声，是学习价值的经验代理，不是梯度估计。**F2S（低）**：带指导上下文直接 RL，不转换。**预算对照（高）**：同算力 OOD 对比完整。
  - 差异空间：(1) VALU 用 H_serve 下独立参考任务上的 g_R 预测参数更新后的效果，HarnessRL 只测即时奖励变化；可以设计实验直接比较"Δg 接受带"和"−g_Rᵀg_H"谁更能预测真实 Δ_transfer。(2) LAHE 面向多步 agent、可执行验证器、非空且固定的部署 harness。(3) F2S 把提示后的动作转成无提示样本。
  - 可借用：用空变异 95 分位定下界、组内极差中位数定上界的阈值标定法，可直接用于 LAHE 的 ΔU 符号稳定性阈值；提案与接受分开调用；指导字段按季度上限递减的撤除时间表；回滚率指标；含冷启动的同算力报告方式。
  - 是否作 baseline：建议作 VALU 的对照评分器，不作整体系统 baseline（任务形态差异太大）。实现：对每个 LOHI 候选干预，在冻结学生上对失败状态重采样算 Δsuccess，按空变异标定的 [ε_low, ε_high] 带接受；与 VALU 在同成本下比较排序 regret。
- 原文关键句："The critic accepts a candidate update only after measuring its effect on the current frozen policy, and accepts a rollout or rubric update only when that effect lies within the corresponding calibrated acceptance band." (§1, p2)

## [2610.10426] CoTrace: Data Recipes for Training Terminal Agents with Harness–Model Co-Evolution（CoTrace）
- 基本信息：2026-10-07 / UCSD、Salesforce AI Research、华盛顿大学 / 文中未给代码链接（称发布每轮被接受的 harness 配置；harness 搜索依赖专有 meta-agent）
- 问题与动机：现有协同进化把 harness 搜索产生的轨迹当作无差别回放池，忽略了"一条轨迹对训练的价值取决于它在哪个 harness 下生成"。一个例子：harness 更新多解决了 9 个任务，但用混合候选成功轨迹训练出的模型更新全部被晋升规则拒绝（§1）。
- 方法：
  1. 交替优化 H_{t+1} ≈ argmax_H J(θ_t, H)，θ_{t+1} ≈ argmax_θ J(θ, H_{t+1})（Eq. 1）。harness 搜索在 HarnessX 的类型化配置空间里做两代锦标赛（5+5）。
  2. Route（§2.2.1, Algorithm 3, Table 7）：失败视图用确定性规则定位"最早未恢复的失败"并归因（ENV / GRADER 隔离，TOOL 类送 harness 进化，MODEL 类送模型训练，置信 <0.6 隔离），聚类后交给 harness 搜索。模型视图只保留**指纹（prompt 模板 + 工具绑定 + processor 的哈希）与采用 harness 一致**的验证成功轨迹，每任务 ≤1 条、总数 ≤100、历史 ≤40%，并统一注入 H_{t+1} 的 system prompt；覆盖任务 <100 时，用 (θ_t, H_{t+1}) 在新任务上补采。RL 版直接在 H_{t+1} 下在线采样（DPPO，丢弃零方差组）。
  3. **Ratchet 接受规则**（Eq. 3）：在冻结的 102 任务 promotion split 上与在任者逐任务比较，**新解决数 w > 新破坏数 ℓ 才晋升**；平局只在评测完全无基础设施异常时接受。harness 候选在 θ_t 固定下评，模型候选在 H_{t+1} 固定下评，使每次增益只归属一个组件。模型被拒时用新采集的数据重试，不在旧数据上重训。
  4. Refresh（Eq. 4–5）：任务"已被在任者解决且已收进 SFT 语料"才退役，从池中按领域分层补到 50 个。
  5. 2×2 交叉评测：Δ_M(H) = J(θ_{t+1}, H) − J(θ_t, H)，交互项 I = Δ_M(H_{t+1}) − Δ_M(H_t)（§4.1, Table 3）。
- 实验设置：Tmax（约 2,200 个终端任务）切出 102 任务 promotion split、50 任务轮换 evolve 集、≤100 RL 任务；OOD 为 Terminal-Bench 2.1（89 题）和 SWE-bench Lite（300 题）。Qwen3.5-9B 为主、4B 辅助；LoRA r32/α64、2 epoch、lr 2e-5、序列 4096；RL 每阶段 2,304 episode、100 任务、8 样本/prompt；评测贪心解码。基线 harness 是已人工调过多轮的 HarnessX 配置，作者说若换成薄 scaffold，harness 增益会"大约翻倍"（App. D.3）。
- 关键结果：
  - Table 1（p6）9B：harness-only 77→81；mixed siblings 77→86（ΔH +9，ΔM 0）；CoTrace-SFT 78→88（+4 / +6）；CoTrace-RL 78→90（+5 / +7），之后的 RL 候选 85 被拒。4B：CoTrace-SFT 65→69 全部来自 harness，3 个模型更新全被拒；CoTrace-RL 67→79 全部来自模型。
  - Table 2（p7）：mixed siblings 每轮 149–308 条轨迹，模型更新 0/3 被接受；winner-only + SFT-gen 每轮 30–50 条，2/5 被接受、共 +6，每轮 47 GPU-h（mixed 为 54）。按 prompt/completion 对计，两者样本量相近（618–1335 vs 526–948）。
  - 4B SFT 失败原因：匹配后每轮只剩 2/3/2 条轨迹，低于补采阈值，属于数据饥饿；RL 只需组内奖励方差就能推进（App. E.6）。
  - **固定外部 harness 下的迁移（§4.3, Fig. 5, Table 12）**：TB2.1 在基线 harness 下，SFT checkpoint 18.3±2.5 vs base 18.7±1.5（89 题），RL 平均约高 1 题，都在试次间波动内。SWE-bench Lite 在三者共用的 mini-swe-agent 下：base 34.7%、SFT 24.7%、RL 36.7%（RL vs base McNemar p=0.52）；换成各自 co-evolved harness 后为 37.3% / 35.0% / 41.0%。SFT 在外部 harness 下 no-patch 从 108 升到 155。checkpoint 本身的增益在外部 runtime 下基本消失，SFT 甚至变差。
  - 2×2 交叉评测（Table 3）：一次转移中 J(θ0,H)=78、J(θ1,H)=82、J(θ0,H')=82、J(θ1,H')=86，I = 0，增益可加。
  - 噪声与晋升（App. C.5, E.7）：单次评测噪声约 ±2 任务（最坏 5）；17 个在 evolve 集上赢了搜索的 harness 候选，只有 9 个在 promotion split 上变好，平均 +0.18 任务；不用晋升规则时 4B 链的 evolve 集通过率 26.7% → 0.0%。216 个 changeset 中，加新工具的提案没有一个被接受（Table 13）。
  - 成本（Table 5, App. C.4）：评测占 37–57%，harness 搜索 14–57%，**SFT 梯度步只占 4%**。
- 局限：
  - 作者承认：每条链只跑一次；±2 任务噪声下 1–2 题的差别不能当排名；一个模型家族、一个任务源；SFT 与 RL 算力未对齐；依赖专有 meta-agent；课程饱和后链即停止（App. B）。
  - 我看到的：(a) promotion split 被两类晋升决策反复使用，对它存在选择偏差（作者自己也不把它当测试集）；(b) 主对照同时改变了指纹匹配、新鲜度、覆盖、每任务上限、历史比例，不能单独归因到"provenance 匹配"（作者承认）；(c) w > ℓ 不是显著性检验，在 ±2 噪声下 3 win / 1 loss 这类晋升很可能是噪声。
- 与 LAHE 的关系：
  - 覆盖组件：**H_serve 迁移评测（中-高）**：§4.3 测了"在固定的外部 harness 下 checkpoint 是否变强"，给出负面结果；2×2 交叉评测与 Δ_transfer 同构。**协同进化循环（高）**。**预算对照（中）**：有 GPU-h/iter 和 GPU-h/已安装任务的统一记账。**F2S（低-中）**：只做"按 harness 指纹匹配 + 注入目标 system prompt"，不剥离提示。**LOHI（低）**：不改变教学方式，只路由数据。**VALU（低）**：靠 w > ℓ 的实测晋升，不做学习价值预测。
  - 差异空间：(1) CoTrace 的训练数据只能来自"目标 harness 下的成功轨迹"，弱模型时数据饥饿（4B 每轮 2–3 条）；LOHI 在失败状态上主动产生经验证的正确动作，正好针对这个瓶颈。(2) CoTrace 的模型更新在 H_{t+1} 下晋升，LAHE 坚持在固定 H_serve 下衡量。(3) VALU 有机会替代昂贵的晋升评测：评测占 37–57% 成本，梯度只占 4%，这是"用梯度内积预筛候选"的成本论据。
  - 可借用：harness 指纹哈希和每条轨迹的 provenance 记录；确定性失败路由规则表（Table 7）；w > ℓ 配对晋升 + "平局需干净运行"；2×2 交叉评测与交互项 I；"已解决且已收割才退役"的课程刷新；GPU-h/已安装任务记账；meta-agent 的"证据契约"（失败簇、因果机制、确切补丁、预测受影响任务集、回滚条件，App. D.4）。
  - 是否作 baseline：**必须**作数据配方对照。实现：(a) harness-matched SFT：只用指纹与 H_serve 一致的验证成功轨迹，加新鲜补采；(b) mixed-pool SFT：混合所有候选 harness 下的成功轨迹。两者与 LAHE 同 token 预算，用来排除"LAHE 的收益只是因为数据格式与 H_serve 一致"。
- 原文关键句：
  - "a rollout that is on-policy for the weights can become off-distribution once the harness changes its prompts, tools, or observation processing" (§4.2, p8)
  - "Checkpoint-only gains largely disappear under a foreign runtime." (§4.3, p9)

## 本组小结

### 对 LAHE 创新性的威胁（按严重程度排序）
1. **HarnessAdapt-RL 已覆盖 RQ1 的"反馈粒度"维度，也已做了固定部署 harness 分解。** 它比较了近答案提示 / 机制级提示 / 通用流程三档训练期指导，部署时全部移除，在固定 H0 下评测，结论是机制级最好（38.3 vs 32.7 vs 34.1，Table 1）；还用 2×2 评测分开了"模型能力"和"模型–harness 配对"（Table 2）。LAHE 不能再把"训练期提示粒度会影响去掉提示后的能力"当新现象，RQ1 要收窄到"同一失败状态上的逐步干预（含恢复委托、观察呈现）"以及"经 F2S 转换后"的比较。它的接受规则已经包含 trainable rate，LAHE 也不能说已有方法"只看执行成功率"。
2. **HarnessRL 的 JIT critic 已实现"在当前冻结学生上实测候选干预、按上下界接受"。** 上界拒绝"帮得太多"的指导，正是 VALU 想捕捉的"有学习价值的帮助程度"的一个廉价经验版本，而且消融支持它（去掉 critic 后 ID 64.5 → 59.5）。VALU 必须正面证明比"即时效果接受带"更能预测 Δ_transfer，否则会被认为梯度内积是不必要的复杂化。
3. **Yu et al. 已做"在学生自己轨迹上局部纠错再 SFT"，并把"让 harness 进化感知后续微调"列为 future work。** Salesforce 同时有 Yu 和 CoTrace 两篇，下一步很可能就是 LAHE 的方向。局部纠错本身不能当贡献，LAHE 需要尽快拿出 VALU + 受控干预选择的结果。
4. **CoTrace 已提出 provenance 匹配和 2×2 交叉评测。** 威胁中等，主要要求 LAHE 必须控制"harness-matched SFT"这个强对照。

对 LAHE 有利的证据：HarnessAdapt-RL 的 tool/hook 进化在固定 H0 下没有显著的模型增益（+0.7 [−0.9, +2.3]）；CoTrace 的 SFT checkpoint 在外部 harness 下变差（SWE-bench Lite 34.7% → 24.7%）；HarnessRL 中指导侧方法几乎不迁移到 OOD（RuscaRL 44.3 vs GRPO 43.9）。三篇共同说明：按执行成功率或可训练性选 harness，得到的多是配对增益，而不是可迁移的模型能力。这就是 LAHE 的动机，可以在 related work 里直接引用这些数字。

### LAHE 最值得借用的
- HarnessAdapt-RL 的 2×2 评测（策略 × {H0, 进化 harness}）和"增益之差"的配对 bootstrap；CoTrace 的交互项 I。
- HarnessRL 的阈值标定法（下界 = 空变异 95 分位，上界 = 组内极差中位数），可直接用于 ΔU 的符号稳定阈值。
- Yu 的失败 turn 定位 + 单 turn 重写 + N=3 judge 流水线，用作统一教师纠错基线；完整专家模仿用作已知有害的负对照。
- HarnessAdapt-RL 的机制级 skill 提示词和泄漏筛查；CoTrace 的失败路由规则表、harness 指纹和证据契约。
- rollout / 教师调用 / GPU-h 分项记账（HarnessAdapt-RL Table 6/13，CoTrace Table 5）。

### 发现的 LAHE 方法或理论问题
1. **弱学生上 g_R 可能接近 0。** REINFORCE / 组相对梯度需要组内有成有败。HarnessAdapt-RL 中 GRPO 有 50.9% 的组全败（Table 7）；CoTrace 4B 每轮只有 2–3 条匹配成功轨迹。LAHE 最需要干预的恰好是学生大量全败的任务，这时 H_serve 下的 g_R 噪声最大甚至为零。需要预先设计：参考任务按学生通过率分层抽样、只用有方差的组，或者用 partial-credit 验证器。另外，HarnessAdapt-RL 中只对全败任务给 skill 的 Skill-Gated 反而更差（−5.0），虽有混杂，但提示"只在失败状态上干预"不一定最优，LAHE 应保留"在部分成功任务上干预"的对照。
2. **一阶单步近似可能看不到"harness 适配损伤"。** Yu 的退化来自 2 epoch LoRA 后的规划节奏漂移，表现在长轨迹末端不提交；小步长下的单步 −g_Rᵀg_H 不一定能反映这种多步、多 epoch 的效应。建议在 Phase 2 用"完整专家轨迹模仿"作已知有害干预，检验 VALU 能否给它负分。
3. **F2S 的"去提示"可能带来另一种分布偏移。** 学生在提示下生成的推理可能引用提示内容。剥离提示但保留原推理，样本会自相矛盾；改写推理，样本就变成离策略内容，接近 Yu 中有害的"教师内容"。HarnessAdapt-RL 的做法是保留提示上下文、只 mask loss，应作为 F2S 的对照：保留提示 + mask / 剥离 + 改写推理 / 剥离 + 只保留动作。
4. **信息合法性检查要覆盖教师侧。** Yu 的教师能看到"失败的 checkpoint"（评分器信息）。LAHE 的 F2S 过滤除了检查样本是否用了隐藏信息，还要检查干预或教师生成时是否读过评分器产物。
5. **统计功效。** 这四篇的增益和噪声：Yu +1.7（SEM 约 0.7–1.0）；CoTrace 单次评测噪声 ±2/102；HarnessAdapt-RL 每配置只训练 1 次。LAHE 在 AppWorld + 4B LoRA 上预期的 Δ_transfer 可能也只有 1–3 点，正式结论需要 ≥3 个训练种子 + 配对检验，且应在 Phase 1 先估噪声再定样本量。
