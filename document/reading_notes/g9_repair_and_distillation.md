# g9 精读笔记：反事实修复、步级提示、决定性步、harness 感知蒸馏、scaffold 可内化性

读者任务说明见 `_brief_for_readers.md`。对照方案为 `MSH_CoEvolution_Research_Proposal_v0.3.md` 的 §0、§3、§4、§5。"与 v0.3 的关系"一栏按三个贡献分写：贡献 1 = MSH（决定性步 + 帮助阶梯 L_0–L_4 + 修复距离 κ + 拼接）；贡献 2 = 按可学性与可部署性决定内化或外化；贡献 3 = 三方共享帮助画像的协同进化。五篇的正文和附录都已读完，HAD 附录 A 与 Scaffold 附录 D 的证明逐段读过。节号、表号、页码按原文。

---

## [2605.25338] CausalFlow: Causal Attribution and Counterfactual Repair for LLM Agent Failures（CausalFlow）
- 基本信息：2026-05-25；UC Davis（Bonagiri, Borkar, Anderias, Rafatirad, Homayoun）；代码 https://anonymous.4open.science/r/CausalFlow-6B2C（附录 C.8）。
- 问题与动机：失败轨迹通常只被记录或启发式重试。作者把轨迹建模为依赖链，用逐步反事实干预找出"替换后能把失败翻成成功"的步，再生成最小编辑修复，得到（错误步，修正步）对。用途有两个：测试期修复，以及"适用于"离线偏好学习或奖励模型的监督。
- 方法：
  - 轨迹 τ=(s_1,…,s_T)，每步依赖之前所有步。干预第 i 步就是用 s̃_i 替换它并重新执行后继步，记作 τ[i←s̃_i]（§3）。
  - **CRS 公式**（Def. 1，式 1）：对第 i 步生成 K 个替换提议 {s_i'^(k)}，CRS(s_i) = max_{k∈{1..K}} 𝟙[V(y(τ[i←s_i'^(k)]), x) = 1]。它是二值量，K 个提议里有一个翻成成功就记 1。算法 1 对 i=1..n−1 的**每一步**都计算，不是只找最早的一步。实验取 K=3（§5.3）。
  - **替换提议的来源**：提示一个 LLM（与该 benchmark 的 agent 同一模型），输入步内容、前文和失败反馈，生成 K 个"minimally edited"修正（§4.1）。附录 A.3 图 2 的修复 prompt 里**放了 gold 答案**（"Correct Answer (FOR REFERENCE ONLY)… DO NOT directly use it"），附录图 3 的归因 prompt 也含 gold 答案。
  - **"最小编辑"的定义**（式 2）：Minimality(s_i, s_i') = (m/L)·(1 − ½·||x|−|y||/L)。x、y 是两步的 token 序列，L = max(|x|,|y|)，m 是逐位置相同的 token 数。这是纯词面相似度，与学生分布无关。
  - **搜索方式**：没有搜索过程。只是在 K 个通过验证的提议中取 Minimality 最大的一个（式 3）。消融比较了词面、编辑距离、语义余弦三种选择器（表 8、9）。
  - **验证方式**：MBPP 用 Docker 确定性重执行；GSM8K、SealQA Hard、MedBrowseComp 用"predictive re-execution"，即 LLM 预测结果或 LLM 评分（§5.3、附录 A.5）。文中只说"recomputing only affected descendants"，没有说明后继步是由 agent 重新生成还是按依赖重算。**未在文中找到"修复后让学生无帮助续写"的描述。**
  - 另有三 agent 共识分数：Consensus = ⅓(CRS + Σ_{j∈{B,C}} c_j a_j)，阈值 0.5（式 4），只在 GSM8K 上计算（表 5）。
- 实验设置：GSM8K（Gemini 2.0 Flash Lite + 计算器）、MBPP（GPT-5 Chat + Docker 测试）、SealQA Hard 与 MedBrowseComp（Gemini 3 Flash，搜索 + 抓取，最多 15 / 10 步）；共 3004 题；基线为 Direct、Self-Refine、Self-Reflection；**没有任何训练**；总 API 成本约 $130（附录 A.10）。
- 关键结果：
  - 1299 条失败中修复 555 条（42.7%）。各 benchmark 修复率 52.4 / 41.2 / 21.9 / 44.5%，Minimality 0.87 / 0.82 / 0.79 / 0.84（表 1）。MBPP 上 Self-Refine 修复率 80.3% 更高，但 Minimality 只有 0.68。
  - 修复后准确率：MedBrowse 0.308→0.616，SealQA 0.425→0.551，GSM8K 0.750→0.881。GSM8K 只是追平 Direct 的 0.881，因为结构化日志让初始准确率掉了 13.1 点（表 2）。
  - CRS Precision 0.72 / 0.84 / 0.68 / 0.78（表 5）。
  - 修复 prompt 去掉 gold：SealQA −21.24pp，MedBrowse −5.99pp，MBPP +6.37pp，GSM8K +0.55pp（表 11）。
  - 选择器一致率：词面与编辑距离 88%；词面与语义在 MedBrowse 上只有 52%（表 9）。
  - 失败多是局部的：多数被修复的轨迹只有 1–3 步 CRS=1（§6.3、附录 D.1）。
- 局限：作者承认的有：提议质量决定能否找到责任步；重执行成本高；检索缺口无法靠局部修改修复；结构化日志降低初始准确率；依赖标注质量。我看到的有六点。(1) 测试期"修复"用到了 gold 答案和 verifier，不是可部署的推理期方法，表 2 的增益是 oracle 辅助下的上限。(2) CRS Precision 的 TP 定义就是"存在翻转提议"，与 CRS=1 等价，这个指标近乎同义反复（附录 C.6）。(3) 4 个 benchmark 中有 3 个的"验证"是 LLM 判断而不是环境执行，人工审计精度 90.9% / 86.2%（表 10）。(4) 没有训练实验，"可用于 DPO / 奖励模型"只出现在附录 B 的 future work。(5) 主结果没有误差棒，随机性只在 12 条失败轨迹上测过（表 7，修复率标准差 6.81pp）。(6) 全部是闭源 API 模型，拿不到对数概率。
- 与 v0.3 的关系：
  - 贡献 1（重合度：中高，集中在"定位"环节）：
    - 重合：逐步反事实替换、重执行、用 verifier 判断是否翻转来定位责任步，这正是 v0.3 §4.2"用环境判定，不用 LLM 判断哪步错了"的做法。"最小修复 + （错误步，修复步）作为监督"在叙事上也与 MSH 的"最小帮助"撞名。v0.3 §3.4 把"帮助只作用于经反事实验证的决定性步"列为新的部分，这一条**单独不再成立**，必须引用 CausalFlow（以及它引用的多 agent 版本 DoVer）。
    - 差异（实质部分未被覆盖）：(a) "最小"指的东西不同。CausalFlow 最小化修复步与原错误步的**词面差异**；MSH 最小化接受分布到学生分布的 **KL（κ = 依赖度 + 稀有度）**，度量学生离"自己做对"有多远。两者可以相反：词面上很小的改动（比如改一个 ID）可能是学生极难自己采到的动作。(b) 帮助阶梯：CausalFlow 只有一档，由 LLM 直接写出替换步（约等于 L_4），而且生成者能读 gold 答案，按 v0.3 §4.3 的禁读清单属于泄漏。它没有 L_0–L_3，也不在档位之间选择。(c) 修复判据：CausalFlow 是单次翻转（K 个里成功 1 个即可）；MSH 是 n 次学生无帮助续写的成功率 Q̂ ≥ β。(d) 训练：CausalFlow 不训练；MSH 产出"学生前缀 + a* + 学生续写"的整条轨迹，并实测 J。(e) 环境：CausalFlow 的多步 agent 只有浏览类，最多 15 步，结果靠 LLM 判分；AppWorld 有确定性 verifier。
  - 贡献 2（重合度：低）：§6.4 和附录 C.5 把责任步聚类成技能缺陷类别，说可用于课程或定向微调，但没有内化/外化分流。
  - 贡献 3（重合度：无）。
  - 可借用：(1) K=3 之后修复率增益变小（§6.5），可作为每档采样数 m 的下限参考。(2) 表 11 的"去 gold"消融说明生成者能读的信息对修复率影响很大，这支持按信息集合 I_ℓ 给帮助分档；我们可以做同样的"去训练集参考解"消融，量化 L_3 对参考解的依赖。(3) 表 9 说明最小性度量的选择会改变选出的修复，可以用来论证"最小的定义本身是设计选择"，而 κ 是从学习目标推出来的（v0.3 §4.5 命题 2：κ 给出可实现性差距的上界）。
  - 作为 baseline：应该作为。实现"CausalFlow-SFT"：用同一定位器，修复只用 L_4，按式 2 的词面最小选 a*，拼接与训练同 MSH。再加"CausalFlow-DPO"：用（原错误动作，a*）对做步级 DPO。这样可以分离"按 κ 选档"和"反事实定位"各自的贡献。
- 原文关键句："CRS(s_i) = 1 if at least one replacement of s_i flips the verifier outcome from failure to success"（§4.1，p.4）；"The gold reference is provided as reference only and the repair prompt explicitly instructs the model not to use it directly"（§6.5，p.8）。

---
## [2608.24114] AHEAD: Adaptive Hindsight with Environment-Augmented Distillation for Agentic RL（AHEAD）
- 基本信息：2026-08-25；AWS AI Labs + Purdue（Jin, Wang, Lingam, Kumar）；文中提到 Project Page 和 Model Card，但没有给出链接。
- 问题与动机：GRPO 给整条轨迹同一个 advantage；已有自蒸馏方法（RLSD、SDAR、Skill-SD）给每一步相同的任务级特权信息（PI）。作者认为常规步只需要确认，错误步需要纠正方向，所以按步类型分配不同的 PI。
- 方法：
  - **错误步怎么识别**：把失败轨迹整条交给 LLM analyzer（默认 Claude Opus 4.7），一次调用同时选出错误步集合 E_τ，并为每个错误步写一条纠正提示（§2.2，附录 G.2 图 15）。prompt 要求最多 {max_steps} 个"KEY decision steps"，同时输出 first_fatal_error，可选附上同任务的成功轨迹作参考。**没有反事实验证**。
  - **提示内容**：要求"一句祈使句，告诉 agent 这一步应采取的正确动作；不要描述哪里错了"（图 15）。附录 G.2 说明提示必须点名正确的对象或查询。只有这一档强度，**没有提示强度的选择**。
  - **PI 构造**（式 4）：所有步都把下一时刻环境观测 o_{t+1} 作为 PI；错误步额外加上纠正提示。只处理失败轨迹（式 5），成功轨迹保持原 GRPO advantage。
  - **提示怎么用于训练**（式 3、6、7）：δ_{t,ℓ} = log π_old(y_{t,ℓ}|h̃_t, y_{t,<ℓ}) − log π_old(y_{t,ℓ}|h_t, y_{t,<ℓ})，在学生**自己采样的 token** 上计算；w = clip(exp(sgn(A)·sg(δ)), 1−ε, 1+ε)；Ã = A·[(1−λ_k) + λ_k·w]（原文排版不清，按"Ã 与 A 同号"的说明取乘法形式）。λ 从 0.5 线性衰减到 0（D=50 步）。提示不进入学生 rollout，也不生成新动作；推理期不用任何 PI。
- 实验设置：ALFWorld、WebShop、Search-QA；Qwen2.5-3B/7B、Qwen3-1.7B；GRPO 训练 150 步，8×H100，每批 16 任务 × 8 rollout；基线 GRPO、Skill-GRPO(*)、OPSD、Skill-SD、RLSD、SDAR，基线数字取自 Lu et al. 2026b。
- 关键结果：
  - ALFWorld 7B 94.5，GRPO 81.2，SDAR 85.9；1.7B 67.2 vs GRPO 46.1；WebShop-Succ 7B 83.6 vs 72.6（表 1）。
  - 消融（表 2）：**限制每条轨迹只标一个错误步**，WebShop-3B 从 73.4 降到 47.7（−25.7），ALFWorld-7B 从 94.5 降到 86.7；去掉提示，ALFWorld 掉 7.0–14.1 点；把 PI 也用到成功轨迹上，1.7B ALFWorld 掉 18.8 点。
  - 换 analyzer（表 3）：3B 上四个 analyzer 相差 7.9 点，1.7B 上只差 0.8 点（67.2–68.0）。作者的解读是"the bottleneck there is the policy's capacity to act on corrective information"。
  - |δ| 区分错误步与常规步的 AUROC 为 0.87（均值 0.37 vs 0.17）；经过裁剪和混合后作用到 advantage 上的权重 AUROC 为 0.70（附录 E.3 图 10）。
  - 表 1 引用的 Skill-GRPO（训练时带技能、测试时撤掉）与 Skill-GRPO*（测试时保留）：ALFWorld 7B 69.5 vs 88.3，3B 60.2 vs 80.5，1.7B 21.1 vs 28.1。
- 局限：作者承认依赖大模型 analyzer；错误细微、累积或属于遗漏时 analyzer 可能定位不准；轨迹较短、奖励二值。我看到的：错误步由 LLM 标注，"错误"不等于"决定性"。表 2 的"单错误步"是 LLM 选出的一步，不是经验证的可修复步，所以它不能直接否定"单个决定性步"，但说明一条失败轨迹里经常有多处需要纠正的决策。
- 与 v0.3 的关系：
  - 贡献 1（重合度：中）：重合在"只在错误步给纠正提示、常规步不给"以及"提示只在训练期出现"。差异有四点。(a) 定位靠 LLM，不做反事实验证。(b) 提示只有一档，介于 L_3 和 L_4 之间（点名正确动作，但不给代码），不按状态选强度。(c) 提示不用于生成修复动作，只用于给学生原有错误动作的 token 重加权，不产生"学生做对了"的数据。(d) 训练用 RL（GRPO），不是拼接 SFT。v0.3 的"按 κ 选档 + 拼接 + 无帮助续写验证"没有被覆盖。
  - **对 MSH 的威胁**：表 2"w/o multi-step"掉 25.7 点，说明失败轨迹常有多处错误。如果 AppWorld 上也是这样，"单步替换 + 学生续写"的覆盖率会受限，因为学生续写时会再犯后面的错。v0.3 §4.2 已经要求统计"多步失败"比例，应把它升为 Phase 1 的 Go/No-Go 指标，并提前设计"迭代修复"：修完 k* 后，在续写失败的轨迹里再找下一个 k*。
  - 贡献 2（重合度：低）：表 3"小模型用不上更好的提示"是可学性随模型容量变化的证据，支持 κ 要针对当前学生测量。Skill-GRPO 与 Skill-GRPO* 的差距（7B 上 18.8 点）是"部署期保留帮助（外化）比训练后撤掉（内化）好很多"的现成证据，可以在 v0.3 §1.2 问题二或 §5 引用。
  - 贡献 3（重合度：无）。
  - 可借用：(1) δ 就是"带帮助 vs 不带帮助"的对数概率差，在学生自己的错误动作上计算，AUROC 0.87。它可以作为定位器的廉价先验：先对每步算一次 L_1 或环境反馈条件下的 |δ| 并排序，只对前 K 个做反事实续写，节省 rollout。(2) "只处理失败轨迹 + λ 衰减"可作为 RL 扩展（v0.3 §7.6 的 P6）的配置起点。(3) 图 15 的 analyzer prompt（max_steps、first_fatal_error）可以直接改成 v0.3 定位器的第一版 prompt。
  - 作为 baseline：建议作为 RL 线的对照（P6）。SFT 线可做"AHEAD-hint-SFT"：LLM 定位 + 单档祈使提示 → 学生带提示重采样 → 选成功的拼接。它等价于"固定 L_3、LLM 定位"的 MSH 消融。
- 原文关键句："routine steps need little additional guidance, while critical error steps require corrective direction that environment feedback alone cannot provide"（摘要，p.1）；"Restricting the analyzer to a single error step per trajectory costs up to 25.7 points (WebShop-3B), since failed episodes rarely contain just one mistake"（§3.3，p.8）。

---
## [2610.10478] Before They Can Solve: Predicting Post-Training Coding-Agent Performance from Base Models（决定性步探针）
- 基本信息：2026-10-07；NVIDIA + 明尼苏达大学 + UC Berkeley（Yu, Bukharin, … , Jiao）；文中没有给出代码链接。
- 问题与动机：base checkpoint 端到端跑 SWE-bench 几乎全是 0（附录 F 表 8：6 个里有 5 个 pass@1=0）；非 agent 代码基准与后训练表现的相关性很不稳定（HumanEval ρ=−0.394）。作者用前沿模型的**成功**轨迹作上下文，在"决定性步"上探测 base 模型，用来预测哪个 checkpoint 值得后训练。
- 方法：
  - **决定性步的定义**（式 1、2）：成功轨迹中修改代码的步集合为 C，逐步重放得到累积补丁 P_≤T，T* = min{T∈C : V(P_≤T)=1}，即**累积补丁第一次通过测试的那一步**。该步的动作 y* 称为 golden action，满足 V(P_≤T*−1)=0 且 V(P_≤T*−1‖y*)=1。
  - **重放方法**（附录 D、J）：录制代理截获 agent 与模型端点之间的全部请求；每个实例一个独立容器，用 git reset --hard 加 git clean -fd 复位（故意不加 -x）。重放是严格的：重放出的命令与记录不一致就报错，不回退到实时执行。verifier"拒绝"与"无法运行"分开记录。在单调性假设下二分查找 T*，验证次数为 O(log|C|)；不单调的语料有线性扫描模式。前缀缓存同时保存容器镜像和观测日志，10 个前缀上补丁逐字节一致，前缀耗时降低 96%。还有一个对照：重放到 T* 再多一步、不生成任何内容，应逐字节复现原补丁。
  - 三个探针：(1) Decisive-Action BPB = −Σ_{j∈S} log₂ p_θ(t_j|t_<j) / |B|，只在 y* 的语义内容上计损失，屏蔽工具调用的格式 token（式 3，附录 H.1）；(2) Patch MCQ：golden action 与被同一 verifier 拒绝的干扰项 4 选 1，循环旋转选项消除位置偏差；(3) 前缀条件 pass@K：在 T* 分叉，前缀逐字重放，T* 及之后最多 3 步由候选模型自己生成，用 verifier 判定。
- 实验设置：轨迹来自 GPT-5.6-Sol、Opus-5、Kimi-K3 用 mini-swe-agent 在 SWE-bench Verified、SWE-Pro、DeepSWE 上的运行；10 个 base checkpoint；目标是对应后训练模型在 SWE-bench Verified、Multilingual、Terminal-Bench 2.1 上的 pass@1，算 Pearson 和 Spearman；另对 3 个 base 用相同配方 SFT（1000 步，16.8B token）。
- 关键结果：DeepSWE 上决定性步 BPB 的 ρ=0.964，全步平均 BPB 为 0.915（图 2、表 15）。屏蔽格式 token 在 SWE-Verified 语料上把 ρ 从 0.79 提到 0.92（图 7a）。Patch MCQ 逐项独立打分（argmin-BPB）ρ 只有 0.665 / 0.578，联合打分为 0.867 / 0.903（表 2）。前缀 pass@K 在 K=16 时 ρ=0.952；K=32 时 SWE-Verified 前缀的通过率趋于饱和，ρ 反而降到 0.906（表 3）。相同配方 SFT 后，三个探针的排序与 SFT 结果一致（表 1，n=3）。
- 局限：作者承认 n=10、没有置信区间、对比不受控（各家后训练配方不同）、SFT 只有 3 个点。我看到的：决定性步只在成功轨迹和单调累积的状态（代码补丁）上有定义；它是"完成步"，不是"出错步"；论文目标是给 checkpoint 排序，不涉及训练数据构造。
- 与 v0.3 的关系：
  - 贡献 1（重合度：低到中）：名字相同，定义不同。它的 T* 是成功轨迹里"第一次满足 verifier"的步；v0.3 的 k* 是失败轨迹里"最早一个替换后学生能自己续写成功"的步。它的二分查找依赖"一旦通过、之后都通过"的单调性，而我们的替换判定不单调（第 k 步可修复不意味着第 k+1 步可修复），所以二分不能直接用，v0.3 §4.2 的"从早到晚逐个验证"更合适。**它不能直接作为我们的定位器**，但有两种间接用法：(1) 对同一任务的教师成功轨迹算 T*，把学生失败轨迹中"在 T* 之前与教师分叉的那一步"作为定位器候选；(2) AppWorld 的 verifier 检查数据库终态，如果任务的写操作是累积的，可以用二分找"教师轨迹中哪一次写操作让测试通过"，帮助定位器缩小范围。
  - 它的 Decisive-Action BPB 就是 v0.3 中 κ_4 = −log π_θ(a^T|s) 的字节归一化版本。论文实证了"在决定性步上量模型对正确动作的惊讶度"比全步平均更能预测训练后能力（0.964 vs 0.915）。这是 κ 作为可学性代理的一条间接证据，但它是 checkpoint 级的，不是状态级的。
  - 贡献 2、3（重合度：无）。
  - 可借用：(1) κ 的归一化改用 bits-per-byte，并屏蔽工具调用格式 token。这解决了 v0.3 §4.5 局限里"跨状态比较要按 token 数归一化"的问题，也让跨 tokenizer 的教师 / 自教变体可比。(2) 严格重放、"拒绝"与"基础设施错误"分开记录、镜像加观测日志的双缓存、"多重放一步复现原结果"的对照，可直接作为 v0.3 §6.5 执行基础设施的规范。(3) Patch MCQ 的教训：单看一个动作的似然，判断不了它对不对。所以 κ 只能在 Q̂ ≥ β 接受之后用于排序，不能替代环境验证。v0.3 已经这样设计，论文里应写明。(4) K=16 已足够，K 过大会因饱和降低区分度，可参考它设定续写次数 n。
  - 作为 baseline：不适用。可作为 Phase 1 的诊断工具：在 AppWorld 上对多个学生 checkpoint 算决定性步 BPB，检验 κ̄ 与训练后 J 的相关性，对应 v0.3 §6.5 的"校准"步骤。
- 原文关键句："the decisive step: the first step whose cumulative patch flips the repository from failing to passing"（摘要，p.1）；"Decisive-Action BPB alone cannot establish whether an action resolves a task: two actions can receive similar scores even when a single-character difference causes one to pass verification and the other to fail"（§3.3，p.5）。

---
## [2610.02858] Harness-Aware Distillation for Small Language Model Agents（HAD）
- 基本信息：2026-10-02；KAIST AI + 独立研究者（Choi, Moon, Nam, Lee）；摘要说有 project page，文本中没有 URL。
- 问题与动机：部署时 harness 一直在，所以蒸馏小 agent 时学生只需要学"harness 提供不了的教师能力"，例如根据 harness 信息正确行动。标准 OPD 把 harness 当作输入的一部分，模仿教师的完整输出。作者指出 OPD 的三个失败：不标出 harness 改变了教师决策的那些步；不区分 harness 提供的信息与教师的决策能力；接受与 harness 记录矛盾的教师目标（图 1）。图 2：给 OPD 加上 harness，harness 利用率从 65.7 升到 73.1，成功率只从 43.1 到 43.5。
- 方法：
  - harness 在每步观测后附加 h_t，由环境状态和历史确定性计算。x̃_t 是带 harness 的历史，x_t 是把 h_0..h_t 删掉后的历史（式 1）。注意 x_t 不是另跑的一条无 harness 轨迹，之前的动作仍然是在 harness 下产生的。
  - 响应蒸馏：学生在带 harness 的环境中 rollout，教师在同一 x̃ 上生成完整响应，学生对它做 token 平均 NLL（式 2、3）。
  - **with/without harness 的动作对比怎么算**（式 4–6）：在同一个学生访问状态上，教师分别对 x̃ 和 x 各采样一次（温度 1.0，相互独立），得到动作 ã^φ 和 a^φ。用学生**自己的推理** z̃^θ 作前缀，只对动作 token 取平均对数似然：Δ_t = (1/|ã|)·log π_θ(ã^φ | x̃, z̃^θ) − (1/|a|)·log π_θ(a^φ | x̃, z̃^θ)。损失 ℓ_pref = −log σ(βΔ_t)，β=0.5。两个动作相同时 Δ 恒为 0、没有梯度，所以信号只出现在 harness 改变了教师动作的状态。这类状态在 ALFWorld 占 15.5%、WebShop 25.6%、ScienceWorld 19.3%（附录 D.4，含采样噪声）。
  - 有效性过滤：m_t = V(ã^φ | x̃)。若正例动作不在可用动作列表中、使用了未持有的物体、或重复了 harness 报告无效的动作，就剔除这一对。只剔除偏好项，不影响蒸馏项（附录 A.1）。
  - 总目标 L = E[ℓ_dist + λ·m_t·ℓ_pref]，λ 按小批量梯度范数动态设定，使偏好项梯度为蒸馏项的 ρ=0.5 倍（式 7–9）。
  - 理论（附录 A.3）：单独看偏好项，最优分数是 log(P+(a)/P−(a)) + 常数（命题 A.1）；只模仿 P+ 识别不出这个相对变化（观察 A.1）。作者也指出无参考模型的偏好会在 P+=P− 时把动作概率拉平（A.4）。
- 实验设置：ALFWorld（Qwen3-8B→1.7B；Gemma-4-12B→E2B）、WebShop 与 ScienceWorld（Qwen3-30B-A3B→0.6B）。harness 手工设计、与任务无关，只往观测里加文本，不选择也不屏蔽动作。组件分两类：状态跟踪（可用动作、位置和持有物、访问历史、步数预算）和行为监测（重复失败、停滞）（表 1、9）。阈值在蒸馏前用验证集定好。全参数微调，ALFWorld 250 次更新。基线为 OPD、SAGE-OPD、Guided-OPD、SOPD。
- 关键结果：
  - 表 2（有 harness / 无 harness）：ALFWorld unseen 上 HAD 63.43 / 40.30，OPD 47.01 / 31.34，8B 教师 51.49 / 38.06，HAD 超过了教师。WebShop SR 19.6 / 15.0；ScienceWorld score 4.17 / 4.37。
  - 消融（表 6，ALFWorld seen/unseen 平均 SR）：完整 57.4；去掉有效性过滤 50.8；只用正例 52.4；去掉偏好项 43.5。把 OPD、SOPD 的教师查询次数翻倍，也只到 46.7 / 46.8（表 7）。
  - 停滞恢复率 59.7%，基线最高 50.0%，未训练学生 46.8%（表 3）。
  - **"把可学的反馈留在权重里、从 harness 读状态"这一说法的具体证据只有表 4**：评测时隐藏行为监测，unseen 63.43→55.97、seen 51.43→45.00；隐藏状态跟踪，unseen →37.31、seen →40.71；把 harness 判为无效的动作改为硬屏蔽，unseen →55.22、seen →46.43。作者原话是"HAD is not designed to internalize the harness, but our results suggest that it may internalize part of the harness"，并承认行为监测本来触发的步数就更少。没有训练前的可学性测量，也没有因果检验。
  - Gemma 上不带 harness 评测时，HAD 23.88 低于 SOPD 29.85（表 14），作者解读为 HAD 更依赖部署时的 harness。
- 局限：作者承认学生最大 2B、教师最大 30B，只在文本环境；harness 是手写的，学到或自动优化的 harness 可能表现不同（§5）。我看到的有四点。(1) **harness 全程固定，HAD 不决定任何组件的增删**；"内化 vs 读取"是评测期隐藏消融的事后观察。(2) "带 harness 时教师动作更好"是假设，靠有效性过滤兜底，过滤不掉"合法但无益"的动作（作者承认）。(3) HAD 训练后对 harness 的依赖变大（去掉 harness 时跌幅最大），方向与 v0.3 关心的 J(θ, H_0) 相反。(4) 每个设置只有一次运行，没有置信区间。
- 与 v0.3 的关系：
  - 贡献 2（重合度：中。问题表述重合高，机制重合低）：
    - 重合：HAD 的核心原则"distillation into a system with a fixed component should focus on what that component cannot provide"（§5）与贡献 2 的问题"该由模型学会还是由 harness 补上"同源。表 4"行为监测部分内化、状态跟踪仍依赖 harness"是第一份按 harness 组件类别报告内化程度的实证。v0.3 §1.2 问题二和 §3 表 2 目前都没有它，必须补上。
    - 差异：(a) HAD 的分工是**隐式**的，靠"教师有无 harness 时动作是否不同"决定哪些状态受监督，从不对组件做"内化 / 外化"决策；v0.3 对每个失败簇显式分流。(b) HAD 不测可学性；v0.3 用 κ̄_c 在训练前估计。(c) HAD 的 harness 固定且手写；v0.3 的外化组件来自决定性步上验证过的帮助，学会后还会剪掉。(d) HAD 只对比"harness 信息有 / 无"，不区分帮助强度。
    - **判断**：不构成实质冲突。HAD 占了"部署 harness 固定时，学生只学 harness 给不了的部分"这一叙述；v0.3 剩下的是"按实测可学性与可部署性逐簇决定，harness 随之增删"。论文里应把 HAD 写成"给定 harness 下的蒸馏方法"，把 v0.3 写成"决定 harness 应该包含什么"。
  - 贡献 1（重合度：低）：HAD 也在学生访问的状态上、以学生自己的推理为前缀给动作级监督，这与 MSH"只监督 a* 的代码部分"相近；但它不定位决定性步，不选帮助档位，不做环境验证。命题 A.1 的 log(P+/P−) 与 κ 的依赖度项 E_acc[log π_ℓ − log π_θ] 形式相同：HAD 把它当训练目标，MSH 把它当度量。
  - 贡献 3（重合度：低）：没有协同进化，harness 不变。
  - 可借用：(1) 表 4 的"评测时按组件类别隐藏，或改为硬屏蔽"协议，可直接用于 v0.3 §6.4 机制一的 Δ^prune_j 报告。(2) "教师在有 / 无某组件时动作不同的状态比例"是一个不需要训练的组件价值信号，可补充 v0.3 §5.3 的可部署性方案 D2（组件在多少决定性状态上改变了动作）。(3) 硬屏蔽比信息提示差（unseen 55.22 vs 63.43），提示 v0.3 §5.4 的"动作前检查 hook"应优先做成提示，而不是拦截。(4) harness 阈值的标定规则："在未训练模型的成功验证轨迹上触发率不超过 5%"，可用于我们外化组件的触发阈值，减少对正常进展的干扰。(5) 教师查询预算翻倍的公平对照（表 7）。
  - 作为 baseline：应该作为。"固定 H_0 + HAD 蒸馏"是"harness 不进化、只蒸馏"一臂的强对照；同时在 2×2 交叉评测中报告 HAD 学生在 H_0 与 H_t 下的 J。
- 原文关键句："the student mainly needs the teacher-specific abilities that the harness cannot provide, such as acting correctly on harness information"（摘要，p.1）；"HAD is not designed to internalize the harness, but our results suggest that it may internalize part of the harness while still relying on the rest"（§4.3，p.8）。

---
## [2610.27157] Understanding the Benefits of Scaffolds through Computational Separations（Scaffold Separations）
- 基本信息：2026-10-19；CMU + Columbia（Gai, Block, Risteski）；文中没有给出代码链接。
- 问题与动机：简单的推理期 harness（搜索、回溯、聚合）能大幅提升模型。能否把这些收益蒸馏回同尺寸的学生？作者从表示能力的角度解释为什么不能。
- 方法与理论：
  - 设定：harness A 是可以把基模型 M 当 oracle 调用的任意算法，教师为 A[M]。学生 S 用 A[M] 的轨迹做 next-token SFT。问题是 S 能否在一次前向（可带 CoT）中达到 A[M] 的准确率（§1.2）。
  - 定义 1：CoT_{T_c(n)}(Σ, TC⁰)，CoT 长度 T_c(n)=⌈c·log₂(n+1)⌉，每步谓词与终判谓词都是常数深度、多项式规模、logspace-uniform 的阈值电路。
  - 引理 1：CoT_{T_c(n)}(Σ, TC⁰) ⊆ TC⁰。证明是枚举全部 |Σ|^{T_c(n)} = poly(n) 个转录并行检查，深度只增加 2。
  - **定理 1**（假设 NL ⊄ TC⁰），对 N 顶点有向图的 s–t 可达性（STCON）：(i) 局部边谓词 E(A,u,v)=A_uv 属于 AC⁰，BFS 型 harness 用至多 N² 次 oracle 调用和 O(N) 比特外部状态就能判定；(ii) 对任意固定字母表 Σ 和整数 c ≥ 1，STCON ∉ CoT_{T_c(n)}(Σ, TC⁰)。再结合"固定深度、多项式规模、有限精度的 transformer 可被 TC⁰ 模拟"，得到这类学生不可能在所有输入上复现该 harness。证明思路：若 (ii) 不成立，则 STCON ∈ TC⁰；STCON 在一致 AC⁰ 归约下是 NL-完全的，于是 NL ⊆ TC⁰，矛盾（附录 D.3）。
  - 条件要点：结论针对最坏情况（所有输入）；讲的是表示能力，不是可学习性；学生的 CoT 只到 O(log n)；harness 维护随问题规模增长的外部状态，并做多项式次自适应调用。
- 实验设置：(1) Dyck（长度 64，4 种括号）与 5×5 Sokoban，2 层 transformer，约 0.68M 参数；harness 为 VGB（按策略条件成功率做 Metropolis 式回溯）和用 base 模型剪枝的 A*；学生从零训练或从 base 微调；扫描干净数据比例、迭代次数、轨迹数、来源分布（附录 B.3）。(2) 学生尺寸 0.10M–11.5M；简单回溯（verifier 标最后一个 token 错，就删 4 个 token 重写）；模 11 算术上把训练 CoT 长度 L 从 0 扫到 n_ops。(3) Qwen3-1.7B + Branching 树形聚合 harness，DAPO-Math-17k，LoRA 蒸馏成单次 rollout；另在 QED-Nano 4B 上测不同树形状。
- 关键结果：同尺寸学生在所有扫描下都低于教师（图 1、6、7、8）。学生变大后差距缩小：VGB 上最大的学生超过教师，A* 上差距从 0.65 缩到 0.13（附录 C.1）。简单回溯 harness 下，同尺寸学生在 ID 上追平教师（图 2c、表 2）。模算术 n_ops=20 时，训练 CoT 长度 L=19、20 的模型贪心解码追平 harness（图 3b）。Branching 教师用 85 次调用达到 43.6%，学生约 36%；LoRA rank 提高只带来 +2.2 点，换成 4B 骨干则超过教师（§5、图 13）。QED-Nano 上 7 次调用以内的树形状，增益置信区间都包含 0（图 5b）。
- 局限：作者承认只用 SFT 蒸馏、理论是最坏情况下的表示下界、QED-Nano 只跑了一次。我看到的：可控实验的模型极小（不到 12M 参数）；理论和实验都针对"多次调用 + 外部状态"的搜索型 harness，没有覆盖 prompt 规则、观测格式化这类单次调用、局部的 harness 组件。
- 与 v0.3 的关系：
  - 贡献 2（重合度：低。可以作理论动机，但要限定范围）：
    - 能引用的部分：定理证明存在一类 harness 收益（对局部原语的无界组合，加上随问题增长的外部状态），同尺寸学生**无法表示**，因此无法内化。实验显示可内化的程度随"学生能力相对任务复杂度"变化：更大的模型、更简单的 harness、更长的 CoT 都能闭合差距。这可以作为 v0.3 §5.5"外化 vs 内化"的一个**存在性**理论支点，也可以作为"分流必须每轮重估"的依据：模型变大后，原来不可内化的东西可能变得可内化。
    - 不能引用的部分：定理不涉及 κ，也不涉及任何训练前可测的量；它讲的是最坏情况下的可表示性，不是有限数据 SFT 的可学性。它说不可内化的对象是"搜索 / 多次调用"型 harness，而 v0.3 §5.4 的外化组件（prompt 规则、动作前检查、观测格式化）是有界、局部的。按论文 §3.2 的简单回溯结果，这类组件反而更可能被内化。所以不能写成"定理证明了 κ̄_c 大时应外化"。
    - 建议写法：在 §5.5 把它作为"另一类外化理由"：当失败簇需要的是外部状态或迭代搜索（例如 AppWorld 中跨页翻取、跟踪长列表）时，即使 κ 不大也应外化。同时说明 MSH 的单步帮助生成不出这类组件，这是贡献 2 的覆盖边界。HAD 表 4 中"状态跟踪仍依赖 harness"与此一致，可以并列引用。
  - 贡献 1、3（重合度：无）。
  - 可借用：VGB 中的 Ṽ(s) = E_{τ∼M(·|s)}[valid(s∘τ)] 与 v0.3 的 Q_θ(s,a) 是同一个量。论文给了蒙特卡洛估计和学习型估计两种做法（附录 B.1.1），后者可用来降低 Q̂ 的 rollout 成本。"按学生尺寸扫描"的设计可以补充 RQ2：同一个簇在 1.7B 和 4B 学生上，κ̄_c 和分流去向是否不同。
  - 作为 baseline：不适用。
- 原文关键句："a harness confers on the base model a profound gain in representational power, one that training a same-class student on its traces cannot transfer back into the weights"（摘要，p.1）；"successful internalization depends on the student's size, the number of reasoning steps it can take, and the complexity of the strategy it must reproduce"（§1，p.2）。

---
## 本组小结

### 对 v0.3 各贡献的威胁（按严重程度排序）
1. **CausalFlow 对贡献 1：中高。"反事实验证的决定性步"不再是新意。** 逐步替换、重执行、用 verifier 判断翻转、选最小修复、把（错误步，修复步）作为监督，这些 CausalFlow 都有。被覆盖的是"定位与修复"的框架。没有被覆盖的是：κ（学生分布上的最小，而不是词面最小）、L_0–L_4 阶梯及其信息集合与泄漏控制、学生无帮助续写的 Q̂ ≥ β 判据、拼接训练和 J 的实测。判断：不构成实质冲突，但 v0.3 §3.4 贡献 1 的第一条"新的部分"必须改写，表 1 必须加 CausalFlow 一行。论文主张要从"在决定性步上帮助"收窄为"在决定性步上**给多少**帮助，以及用什么尺子选"。另外，CausalFlow 的 CRS 是"K 个提议里有一个成功"，v0.3 的判据是 Q̂ ≥ β；β 取得很低时两者几乎相同，所以论文要报告 β 的敏感性，否则审稿人会把 MSH 的定位器看成 CausalFlow 取 K=m。
2. **AHEAD 对贡献 1 的"单一决定性步"假设：中。** 表 2 中每条轨迹只标一个错误步，最多损失 25.7 点。那是 LLM 标出的"错误"，不是经验证的"可修复步"，但仍说明失败轨迹常有多处错误。CausalFlow 附录 D.1"多数修复轨迹只有 1–3 步 CRS=1"与之可以并存：单步替换足以翻转结果，并不意味着轨迹只有一处错误。建议把"单步可修复率"设为 Phase 1 的第一道 Go/No-Go，并预先设计迭代修复。
3. **HAD 对贡献 2 的问题表述：中。** "学生只学 harness 给不了的部分"已被 HAD 提出并做成蒸馏方法，表 4 也已按组件类别报告"部分内化"。判断：机制上不冲突，因为 HAD 不测可学性、不增删组件、harness 固定。但 v0.3 §1.2 问题二"已有工作靠失败分类、LLM 判断或固定约定来分工"的概括不完整，要加入 HAD，并把贡献 2 的新意写成"显式的逐簇决策 + 训练前实测 κ̄_c + harness 随之增删"。HAD 本身应作为强 baseline。
4. **Scaffold Separations 对贡献 2 的理论动机：低，既是机会也是陷阱。** 可以把它引用为"存在不可内化的 harness 收益"。但它的不可内化对象（搜索、外部状态）不是 MSH 单步帮助能生成的组件。如果写成"定理支持按 κ 外化"，会被审稿人指出概念替换。
5. Before They Can Solve 对三个贡献都没有威胁；它对 κ 的度量方式和执行基础设施有直接帮助。
6. 贡献 3：五篇都没有模型与 harness 的协同进化，没有新增威胁。

### 最值得借用的
- κ 的归一化改为 bits-per-byte，并屏蔽工具调用格式 token（Before They Can Solve 式 3、图 7a）。
- 严格重放、"拒绝"与"基础设施错误"分开记录、镜像加观测日志的前缀缓存、"多重放一步复现原结果"的对照（Before They Can Solve 附录 D、J）。
- AHEAD 的 |δ|（带 / 不带帮助的对数概率差，算在学生自己的动作上）作为定位器先验，AUROC 0.87，可以减少反事实续写次数。
- HAD 表 4 的"按组件类别隐藏 / 改硬屏蔽"评测协议，用于剪枝验证；"教师动作因某组件而改变的状态比例"作为免训练的组件价值信号。
- CausalFlow 表 11 式的"去参考解"消融，用于量化 L_3 对训练集参考解的依赖。
### v0.3 §3 三张表应新增的行（列顺序与 v0.3 原表一致，可直接粘贴）

表 1（训练数据中的帮助）：

| 方法 | 帮助作用位置 | 帮助量 | 是否按状态选择 | 选择依据 | 训练数据里是否含帮助 | 修复是否经环境验证 |
|---|---|---|---|---|---|---|
| CausalFlow（2605.25338） | 替换后能翻转结果的步（每步都测，K=3） | LLM 直接写出替换步（约 L_4；修复 prompt 含 gold 答案） | 选步，不选量 | 词面最小性（逐位置 token 匹配 + 长度惩罚） | 未训练，只产出步级对比对 | 部分：MBPP 确定性重执行，其余 3 个 benchmark 用 LLM 预测 / 评分 |
| AHEAD（2608.24114） | LLM 判定的错误步（每条可多个） | 单档祈使式纠正提示 + 所有步的环境反馈 | 选步，不选量 | LLM analyzer | 不含：提示只进 teacher 分支，用 δ 重加权 GRPO advantage | 否 |
| HAD（2610.02858，可选） | 学生访问的每个状态 | 部署 harness 信息（有 / 无对比） | 否 | 教师动作是否因 harness 改变 | 含部署 harness（部署期也在） | 否，只做 harness 记录一致性过滤 |

表 2（模型学会还是 harness 补上）：

| 工作 | 决策对象 | 决策依据 | 实测可学性 | 实测可部署性 | 学会后是否回收 harness 组件 |
|---|---|---|---|---|---|
| HAD（2610.02858） | 不显式决策；训练只监督 harness 改变教师动作的状态 | 教师有 / 无 harness 信息时的动作对比 + harness 记录有效性过滤 | 否 | 否（harness 手写、固定，部署期始终在） | 否；评测期隐藏消融显示行为监测部分内化、状态跟踪仍依赖（表 4，事后观察） |
| Scaffold Separations（2610.27157） | 推理期 harness 能否蒸馏进同尺寸学生 | 复杂度分离定理（假设 NL ⊄ TC⁰）+ 蒸馏后的实测差距 | 事后实测（蒸馏后的差距），不是训练前估计 | — | 否 |

表 3（协同进化系统）：无需新增。五篇都没有模型与 harness 的协同进化。

§3.4 也要同步修改：贡献 1 的"已有"加入反事实定位与最小修复（CausalFlow；多 agent 版本 DoVer）、错误步纠正提示（AHEAD）、在决定性步上测模型对正确动作的惊讶度以预测训练后能力（Before They Can Solve）；贡献 2 的"已有"加入 HAD 和 Scaffold Separations。

### 发现的 v0.3 方法或理论缺陷
1. 判据退化：见威胁 1，β 低时 MSH 的定位器与 CausalFlow 的 CRS 几乎相同，需要报告 β 敏感性。
2. κ 与正确性无关：Before They Can Solve §3.3 和 Patch MCQ 的 argmin-BPB（ρ 只有 0.665）都说明单看似然判断不了对错。v0.3 在可修复档内"取学生不带帮助时对数概率最大的动作"作 a* 没有问题，但论文不能把"κ̄_c 低"解读为"更可能做对"。
3. 外化候选的覆盖面过窄：贡献 2 的候选组件都来自单步帮助。HAD 表 4 和 Scaffold 定理都指出最依赖 harness 的是状态跟踪、外部状态类组件，而这类组件不会从单步帮助中产生。v0.3 §5.4 的组件类型应补上"状态跟踪 / 外部记忆"，并另行说明它的来源（例如常规 harness 搜索），否则外化一侧只能覆盖局部规则。
4. 外化会加深依赖：HAD 显示按 harness 训练后对 harness 的依赖更大（去掉 harness 时跌幅最大）。v0.3 的外化和"过渡外化"变体有同样风险，J(θ, H_0) 可能下降。v0.3 §7 应预先说明这是可接受的代价，还是需要约束的指标。
5. 硬屏蔽可能伤害 J：HAD 表 4 中硬屏蔽比信息提示低 8.2 点（unseen 55.22 vs 63.43）。v0.3 §5.4 的"动作前检查 hook"若做成拦截，可能降低 J，应默认做成提示。
6. 理论引用边界：v0.3 §5.5 若引用 Scaffold Separations，只能引用"存在不可内化的能力类"和"可内化性随模型容量变化"，不能用来支持"按 κ̄_c 阈值外化"。

