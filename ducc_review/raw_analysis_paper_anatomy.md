<!-- 调研产物，2026-12-23。来源：arXiv API（export.arxiv.org）+ arXiv HTML / ar5iv 全文 + OpenReview API（api2.openreview.net/notes/search）。
本文件只做"写法/结构"调研，不涉及实验设定（那部分见 raw_literature_protocols.md）。 -->

# 顶会分析型/诊断型论文的写法解剖（ICML / NeurIPS / ICLR 2024–2026）

## 0. 调研方法与可信度标注

- **检索通道**：`curl` 走代理（`source /home/work/cjy/envs/proxy_env.sh; proxy_on`）访问 `https://export.arxiv.org/api/query`（元数据）、`https://arxiv.org/html/<id>` 与 `https://ar5iv.labs.arxiv.org/html/<id>`（全文）、`https://api2.openreview.net/notes/search`（真实审稿意见）。WebSearch/WebFetch 不可用，未使用。
- **注意**：`api2.openreview.net/notes?forum=` 会返回 403（ChallengeRequired），但 `/notes/search` 可用；因此审稿意见是用标题/关键词多次 search 后按 forum 过滤收集的，**可能漏掉部分 review**。
- **时间坐标**：今天是 2026-12-23，arXiv 已有 2612 编号，ICLR 2027 投稿已在 OpenReview 上可见。因此本报告覆盖到 2026 年 12 月的最新范式（预注册负结果、oracle ceiling、state-swap 干预）。
- **标注约定**：【已核实全文】= 读过 arXiv HTML/ar5iv 全文的正文（intro + 实验节，附录多数只看了小节标题）；【仅摘要】= 只读到 arXiv abstract；【推断】= 我本人的归纳/判断，不是论文原文。
- **venue 核实**：只把 arXiv `comment` 字段或 OpenReview 记录里明确写出的 venue 标为已核实；其余标【未核实】。

---

## 1. 论文清单（按类型分组）

### 1.1 反直觉实证现象 + 机制解释

#### A. The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A" — arXiv 2309.12288v4【已核实全文】
- venue：ICLR 2024【推断】（arXiv comment 只写"21 pages, 11 figures"）。
- **一句话 claim**："自回归 LM 在 '<name> is <description>' 上训练后，被 '<description>' 提问时对正确 name 的似然**不高于随机 name**"——即训练语料里存在的对称性不会被自动学到。
- **intro 逻辑链（5 步，非常干净）**：(1) 人类类比（Tereshkova 例）说明这种泛化"看似平凡"；(2) 给出形式化定义（训练分布里有 A is B，则 P(B is A) 应升高）；(3) "为什么重要"——它是对逻辑演绎/元学习能力的反证，且**不是**模型不懂演绎（因为 in-context 给 A is B 时它能推出 B is A）；(4) 主动承认测不到"模型是否真的推出 B is A"（LM 学的是"人类会写什么"而非"什么是真的"），把 claim 收窄到"元学习失败"；(5) §1.1 Contributions 列出三条证据。
- **实验骨架**：3 个 finetuning 实验（虚构名人描述反转 / 真实世界知识用 GPT-4 / 指令反转）；模型 GPT-3-350M 与 Llama-1-7B（附录 B.2/B.4 有各自超参扫描）；主证据不是 accuracy 而是**对数似然 vs 随机基线**（Fig. 4，附录 B.5 做统计检验）；附录另有：更大数据集消融（B.7）、prompt tuning 消融（B.8）、in-context 对照（B.6）、scaling 实验（B.3）、算力账（App E）。
- **如何回应"只是规模/设置效应"**：(a) 明确说 in-context 不出现该现象，所以是**训练范式**的限制而非能力上限；(b) 多种 prompt 形式都失败；(c) 承认因算力只测 finetuning，并引用 Grosse et al. 2023 的预训练证据；(d) 附录专门做了 scaling 实验与更大数据消融。

#### B. The Pitfalls of Next-Token Prediction — arXiv 2403.06963v3【已核实全文】
- venue：**ICML 2024**（已核实）。
- **一句话 claim**：把"next-token prediction 无法规划"这一**非正式批评**形式化为两种不同失败：推理期自回归的 snowballing，与训练期 teacher-forcing 的两种机制性失败（Clever Hans cheat / indecipherable token），并证明后者是**训练目标**造成的，换目标即可消除。
- **intro 逻辑链**：先把"乐观派"论证（任何序列分布都能被足够强的 next-token predictor 表达）摆出来，再指出它混淆了两种模式；用"每步 ε 误差沿序列指数放大"说明朴素论证不完整，然后给出本文自己的两条机制。
- **实验骨架（这是我们最该抄的）**：一个**最小合成任务**（path-star 图上寻路）+ 真实模型（Transformer 与 Mamba，证明不是某架构特有）；先确认"训练 loss 拟合了但 in-distribution 失败"；再**为每个假设机制设计一个可量化的指标**（§5 "design metrics to quantify the extent to which the two hypothesized mechanisms occur"）；最后**对每个机制做消除性干预**（teacherless training 去掉 Clever Hans；path reversal 去掉 indecipherable token），看性能是否按预测恢复；附录 F.4 换算术任务复现。
- **如何回应质疑**：理论 + 最小任务 + 消除性干预三件套；"机制被移除 → 失败消失"是最强的因果证据形式。

#### C. Physics of Language Models: Part 3.1, Knowledge Storage and Extraction — arXiv 2309.14316v3【已核实全文】
- venue：【未核实】（arXiv comment 未写会议）。
- **一句话 claim**：把"记住训练句子"与"能抽取其中的知识"分开；在纯 BIO 预训练后模型**无法**用 QA 抽取知识，必须在预训练里混入 QA（knowledge augmentation）才行。
- **写法特点（对我们极有用）**：全文按 **"Result 0 … Result 7"** 编号组织，每个 Result 是一个独立可引用的结论，配自己的实验；这非常适合"我们有一堆小而确定的发现"的处境。
- **实验骨架**：合成人物传记 bioS（每人 6 句、约 50 个模板、3 类增强 multi/fullname/permute）+ Llama 生成的近真实 bioR；模型 GPT2 124M（bioS）/ 302M（bioR）/ 682M（仅用于一张负结果图）、Llama 架构、BERT（§7 双向对照）；三个训练期指标（BIO first-token acc / QA first-token acc / QA generation acc），并显式说明"first-token 与 whole-attribute 精度相近，故省略"。
- **如何回应"合成数据/小模型"质疑**：§2.1 脚注明确写"后续工作已确认结论在预训练 Llama-7B 与 Mistral 架构上成立"——**把规模/真实性验证外包给 follow-up 并在正文点名**，同时保留可控实验的因果力。

#### D. Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design (FormatSpread) — arXiv 2310.11324v2【已核实全文】
- venue：**ICLR 2024**（arXiv comment + OpenReview forum RIu5lyNXjT 已核实）。
- **一句话 claim**：语义等价的 prompt 格式变化可造成中位 7.5 点、最大 76 点的 accuracy 差异，且**不随模型变大、few-shot 变多、instruction tuning 而消失**。
- **intro 逻辑链**：先说"格式选择几乎从不被报告，隐含假设其方差可忽略"；再说这个假设一旦错，**别人论文里的增益归因（数据量/参数量/架构）就都不可信**——把一个"小 nuisance"上升为"整个领域的归因有效性问题"。
- **实验骨架（广度标杆）**：53 个 Super-NaturalInstructions 任务（19 多选 + 34 分类，每任务按 1000 样本计）；6 个模型变体（LLaMA-2-7B/13B/70B、Falcon-7B、Falcon-7B-Instruct、GPT-3.5-Turbo）；每任务随机采 10 个格式；1-shot 与 5-shot；主指标 ranking accuracy，副指标 exact prefix matching；§4.4 用 PCA 说明"格式是 prompt embedding 的可识别变换"；FormatSpread 用 Thompson sampling 快速探索格式空间。
- **如何回应规模质疑**：把"更大模型"直接做成实验轴（7B→13B→70B），并加 instruct 变体与 API 模型；结论是"spread 不消失"，还顺手给出"换格式就能反转模型间优劣"。

#### E. The Illusion of State in State-Space Models — arXiv 2404.08819v3【已核实全文】
- venue：**ICML 2024**（已核实）。
- **一句话 claim**：SSM 看起来像 RNN 一样"有状态"，但电路复杂度上仍在 TC⁰，无法表达置换复合（S₅ 词问题），因此**不能**一般性地解决状态跟踪。
- **骨架**：理论先行（定理：非门控/对角 SSM 在 TC⁰；输入相关转移矩阵或非线性可提升表达力），再用 §6 实证：Transformer / RNN / S4 / Mamba / IDS4 五种模型、token-tagging 形式（故意给最多监督）、训练长度 ≤ n、测试全序列准确率，画"达到 90% 测试准确率所需最小深度 vs 序列长度"。
- **对我们的启示**：这是"理论不可能 + 实证跟随"的范式。**我们没有理论，不要假装有**；但可以借用它的"用最小深度/最小预算阈值随规模变化"这种**阈值型实证**来刻画壁垒。

#### F. Spurious Rewards: Rethinking Training Signals in RLVR — arXiv 2506.10947v2【已核实全文】
- venue：【未核实】。
- **一句话 claim**：随机奖励在 Qwen2.5-Math 上能带来 MATH-500 +21.4 点（真值奖励 +29.1），但**在其他模型族上完全失效甚至变差**；机制是 GRPO 的 clipping 系统性放大 base 模型高先验 token。
- **骨架（"现象→机制→干预→范围"四段式）**：§2 现象（300 步 RLVR，Qwen2.5-Math 1.5B/7B，MATH-500/AMC/AIME）；§3 范围（再加 8 个模型：Qwen2.5-7B/1.5B、Llama3.1-8B(-Instruct)、Llama3.2-3B(-Instruct)、OLMo2-7B、OLMo2-7B-SFT，结论"spurious reward 几乎只对 Qwen 有效"）；§4 机制（拆解 GRPO 目标，推导 clipping 偏置，附录 B.1 给出期望优势与梯度推导）；§5 案例研究（code reasoning 频率）+ **§5.3 显式干预**：prompt 强制"Let's solve this using Python"→ Qwen2.5-Math-1.5B/7B、Qwen2.5-1.5B 分别 +24.2/+15.0/+10.0，而 Llama、OLMo2 变差；python-reward RLVR 在 20 步内把代码使用率推到 >99%。
- **对我们的启示**：**"机制指标可被外部干预操纵，且干预方向与预测一致"**是机制 claim 的最强证据；且"只对某族有效"被写成 finding 而不是缺陷。

#### G. Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? — arXiv 2504.13837v5【已核实全文】
- venue：**NeurIPS 2025 Oral**（已核实）。
- **一句话 claim**：把"能力边界"用大 k 的 pass@k 定义后，RLVR 只提升小 k 采样效率，**不扩展 base 模型的推理边界**；蒸馏才能扩展。
- **骨架**：先立**测量工具**（§2.2 边界度量 + 附录 A.2 低方差 pass@k 估计），再在 3 个域（数学 / 代码 / 视觉推理）测同一结论，然后 §4 "Deep Analysis" 六小节（4.1 base 里已有的推理路径、4.2 蒸馏扩展边界、4.3 不同 RL 算法、4.4 RL 训练步数、4.5 entropy、**4.6 模型规模**），§5 Discussion 给两条解释（巨大动作空间 + 预训练先验是双刃剑）。
- **如何回应规模质疑（教科书级）**：§4.6 先**说明为什么做不了**（o1 无 base；Qwen3-235B 多阶段混合训练无法解耦；R1-Zero 自托管吞吐 ~50 tok/s 无法跑 pass@k），再选一个**纯 RL、base 已知**的近前沿 API 模型（Magistral-Medium，起点 Mistral-Medium-3）做"preliminary"验证：小 k 上多解 7 题（AIME24）/ 8 题（AIME25），k 增大后差距持续收窄。§7 Limitations 承认"最有能力的一批模型与训练管线是闭源的"。

### 1.2 便宜的诊断量 / 预测器，并验证预测效度

#### H. LESS: Selecting Influential Data for Targeted Instruction Tuning — arXiv 2402.04333v3【已核实全文】
- venue：**ICML 2024**（已核实）。
- **一句话 claim**：用 LoRA warmup checkpoint 的梯度特征 + 随机投影，可以**在训练前**给每条指令数据打"对目标任务损失的影响分"，5% 选出数据常常超过全量。
- **骨架（验证"便宜分数"的模板）**：3 个训练模型（Llama-2-7B/13B、Mistral-7B）× 3 个目标任务（MMLU / TydiQA / BBH）× 4 列（Full / Rand / LESS-T / LESS），报告**标准差**（多种子）；Table 3 与 BM25 / DSIR / RDS 对比；**跨模型迁移列 LESS-T**（用 7B 的梯度库给 13B/Mistral 选数据）——这一步同时验证了"分数不是过拟合到单个模型"；§6 分析节专门回答"为什么便宜"（warmup 必需、更多 checkpoint 更好、小投影维足够）。
- **对我们的启示**：我们的 $\ell=-\log\pi_{\theta_0}(a^\star)$ 要做成"预测器"，至少要有：多模型列、随机/启发式基线列、标准差、**跨模型/跨设置的迁移列**、以及"分数的可靠性预实验"（两次独立估计的一致率）。

#### I. GradAlign for Training-free Model Performance Inference — arXiv 2411.19819v1【已核实全文（结构与 intro）】
- venue：【未核实】。
- **一句话 claim**：在**初始化时**用梯度对齐度给网络架构打分，无需训练即可排序候选架构的性能。
- **对我们的启示**：它的效度验证靠的是 **NAS-Bench-101/201 这类"真值表"**——存在一个穷举训练过的 oracle benchmark，因此可以严格算 rank correlation。我们没有 oracle，只能**自己造小规模 oracle**（对每个候选状态真的跑 SFT），这决定了我们必须把"造 oracle"的成本写进 method，并用 held-out 状态做预测效度检验。
- 它的 §9 还主动报告"线性区域数对初始化敏感"——预测器的已知失效模式要自己先说。

#### J. From Quantity to Quality: Self-Guided Data Selection for Instruction Tuning (IFD) — arXiv 2308.12032v5【已核实全文（结构）】
- venue：**NAACL**（已核实）。
- **一句话 claim**：用"答案在给定指令下的条件困惑度 / 答案自身困惑度"之比（IFD）挑数据，少量高 IFD 数据即可超过全量。
- **对我们的启示**：IFD 与我们的 $\ell$ 同属"训练前可算的似然型量"，它的卖点是**与 PMI 的理论联系**（把新量挂到已知量上，降低"又一个启发式分数"的观感）。我们的 $\ell$ 可以挂到"base policy 下的动作先验"这一已有概念上。

#### K. TRAK: Attributing Model Behavior at Scale — arXiv 2303.14186v2【已核实全文（结构）】
- venue：【未核实】（ICML 2023）。
- **要点**：影响函数的现代版本；对我们更重要的是它**验证归因分数的做法**（与 datamodel / 检索基线对比、跨模型迁移），以及 raw_literature_protocols.md 已记录的"分数可靠性随样本量变化"这一教训。

### 1.3 负结果 / 失败模式被写成贡献

#### L. The False Promise of Imitating Proprietary LLMs — arXiv 2305.15717v1【已核实全文】
- venue：**ICLR 2024**（OpenReview forum Kz3yckpCN5 已核实）。
- **一句话 claim**：模仿 ChatGPT 输出只能学到**风格**（长度、用词、权威语气、列表结构），学不到事实性；广覆盖模仿数据甚至让 NQ 下降——开源模型的上限由 base 能力决定。
- **负结果如何变贡献（四步）**：(1) 现象层面给出**双向证据**——人类评审（70% 认为持平或更好）与自动评测（NQ 下降）**互相矛盾**，矛盾本身就是发现；(2) §4.4 把矛盾归因到可测量的风格维度（Table 2 的长度/用词/语气/结构）；(3) §5 给出**建设性解释**（finetuning 只是知识抽取器，因此不该在 finetuning 阶段灌新知识）；(4) §5 末尾专设 **"Potential confounders to our findings"** 段落（预训练污染、只用了 SFT 未用 RLHF/CAI、数据采集方法简单）——**主动列出可能推翻自己的三条路径**。
- **具体数字**：7B：base 17 → ShareGPT-Mix 10 → NQ-Synthetic 22；13B：20 → 15 → 27；ChatGPT 31。毒性反而改善。

#### M. Are Emergent Abilities of Large Language Models a Mirage? — arXiv 2304.15004v2【已核实全文】
- venue：NeurIPS 2023【推断】。
- **一句话 claim**："涌现能力"不是模型性质而是**度量性质**：只要把 per-token 错误率做非线性/不连续变换，任何模型都会看起来"突然涌现"。
- **骨架（最纯粹的"替代解释"论文模板）**：先精确定义被质疑的说法（sharpness + unpredictability 两条）；提出替代解释；然后把它变成**四条可伪证的预测**，每条配一个实验：换线性度量则涌现消失；用更好的统计（更多 token）则消失；涌现跟着"度量"走而不是跟着"任务"走；换度量即可移除涌现。§3 重分析 InstructGPT/GPT-3 算术；§4 对 BIG-Bench 声称的涌现做元分析；§5 **在完全无关的视觉任务上人为制造涌现**（CIFAR100 自编码重建、Omniglot 分类）。
- **对我们的启示**：负结果要写成"**替代解释 + 可伪证预测 + 预测全部被验证**"，而不是"我们试了，没成"。它的说服力来自"我在另一个域也能造出同样的假象"。

#### N. Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing — arXiv 2301.04213v2【已核实全文】
- venue：**NeurIPS 2023 Spotlight**（已核实）。
- **一句话 claim**：一个被广泛默认的前提（"要改知识就改它被定位到的那个组件"）是**假的**：因果追踪的定位结果与 ROME 编辑成功率在统计上不相关。
- **骨架**：§4 正面测量相关性（CounterFact + GPT-J）；§5 **"Reconciling"** ——不满足于否定，而是给出"哪一类编辑问题变体下定位才与编辑一致"，并加额外编辑方法（representation zeroing 等）；§8 独立的 Limitations。
- **对我们的启示**：负结果之后必须有一个"那到底什么时候成立"的收尾，否则审稿人会说"你只是没做对"。

#### O. Why Do Multi-Agent LLM Systems Fail? (MAST) — arXiv 2503.13657v3【已核实全文】
- venue：【未核实】。
- **一句话 claim**：7 个 SOTA 开源多智能体框架失败率 41%–86.7%；失败主要来自**系统设计/协调**而非单模型能力；给出 1642 条标注轨迹与 14 类失败模式分类法。
- **骨架（"机制指标 vs 任务指标分离"的现成先例）**：§3.1 grounded theory 归纳；§3.2 **用标注者间一致性（3 名专家、每轮 5 条轨迹、迭代修订定义）**把分类法做成可复用的测量工具；§3.3 LLM-as-judge 扩到 1642 条；§5.2 把分类法当开发工具；§5.3 **同一模型下只改 workflow / prompt 的干预最多 +15.6%，且"并非所有失败模式都被解决，任务完成率仍然低"**；附录 H.3 用"干预前后失败模式分布的变化"作为调试信号——**这正是我们"机制指标动了、任务级没动"的合法先例**。
- 附录 I 另测开源模型，附录 F 测不同 LLM 的影响。

### 1.4 2026 年的新范式（对我们最直接可抄的三篇）

#### P. On Scope Classification and Current Knowledge-Editing Benchmarks: A Negative Result（INLAY）— arXiv 2608.26292v1【已核实全文】
- venue：【未核实】（2026 预印本）。
- **一句话 claim**：整个 scope-classifier 架构家族**无法被现有 benchmark 奖励**：在 1689 条查询、3 数据集 × 3 条件 = 9 个格子里，**oracle 路由器与一行静态策略完全相等（精确到小数点后四位）**，可获得的最大增益是 0.00 点；"弃答"这一动作为 1689 次里的 0 次最优。
- **负结果如何变贡献（六步，我们可直接照搬）**：
  1. **先造仪器**：为了拿到 per-query 真值，专门做了一个每一步动作都能被执行与打分的系统（冻结模型 + 外部可寻址记忆 + 解码期 unembedding 偏置），使"每个动作的结果"可穷举；
  2. **算天花板而不是比基线**：明说"通常的证据是间接的（消融不该有影响却有、简单基线很强），我们直接算 ceiling"；
  3. **找结构性原因**（这些是反事实 benchmark，问的就是编辑后的答案，所以从参数知识回答必然错；没有负例就无法奖励"拒绝"）；
  4. **亲手构造缺失条件来验证机制**：把一半样本自己的 edit 从索引里扣掉，pooled headroom 从 +0.0000 变成 +0.0420，"弃答"第一次开始赢；
  5. **报告自己方法输在哪里**（WISE 在 Qwen2.5-7B CounterFact 上赢它；RAG 在严格对齐的 RippleEdits 上赢所有方法）；
  6. **自审并公开 bug**（§8：margin gate 在头条协议里其实是 no-op；relation gate 从未生效；两者都不改变头条数字超出噪声的范围）。
- **Limitations 写法（逐条量化）**：McNemar 精确检验只有 4 对不一致 →"suggestive, not established"；只用一个检索栈；**诊断但不修的规模异常**：WikiUpdate 在 7B 上比 1.5B 差，原因是更大模型在噪声证据上更常拒答，而 substring accuracy 把拒答与答错同分——"这是度量的性质，意味着噪声检索 benchmark 上的规模比较系统性低估大模型"。

#### Q. Pre-registered tests of solid-state-physics-inspired LLM compression: a cluster-level negative result at small-language-model scale — arXiv 2609.34292v2【已核实全文（正文结构 + 关键节）】
- venue：【未核实】（2026 预印本，cond-mat.dis-nn）。
- **一句话 claim**：把 5 个"物理启发压缩映射"做成一簇**预注册**检验，4 个预注册结论被否证（1 个混合）；并贡献一套"负结果可发表"的研究纪律。
- **纪律组件（§7）**：git 时间戳预注册 YAML；效应量闸门（3σ、3 种子）；append-only 目录且"负结果可发表"规则；**簇级（cluster）框架**而非单点结论；跨论文一致性检查（重算别人论文里的相关量）。
- **规模处理的两个教训（对我们最关键）**：
  1. **"inversion is specific to the scale tested (up to 350M), whereas the rank-face no-gain result held up to 7–8B"**——把结论按"随规模移动 / 不随规模移动"分开报告，而不是笼统说"小模型结论"；
  2. **跨族研究推翻了规模叙事**："within-family scaling effect 在语料扰动下可复现，但在同参数量的不同族之间符号相反"；"**Replication inside one pipeline is not independence**"；并指出自己声称的"独立族"其实共享位置编码类型；事后（post-hoc）得到的解释必须与原注册 claim 同一标准，因此他们**放弃优先权主张**（有人在一个月前从另一方向得到同一读法）。
- 另有"Pythia 阶梯到 12B，但注册的序参量选错了"这一节——**规模阶梯存在时，失败的可能是你的量而不是规模**。

#### R. Diagnosing Outer Step Computation in Tiny Recursive Models — arXiv 2612.19236v1【仅摘要】
- **要点**：机制类 claim 用**状态交换（state swap）干预**验证；每 recipient 20 个 donor；bootstrap 置信区间；held-out 测试集；**在别人公开的模型上复现同一签名**；最后诚实写"We do not identify which training difference produces each pattern."
- **对我们的启示**：我们的机制 claim（"首 token argmax 从不翻转"）应配一个**可交换/可注入的干预**（例如把正确动作的首 token 概率注入/替换 logits，看下游是否按预测变化），并在**非我们训练的 checkpoint**（如官方 Qwen3-4B 或他人 SFT 过的模型）上复现同一签名。

---

## 2. 共性模板：这类论文怎么组织

### 2.1 "反直觉现象 → 机制解释 → 定量规律 → 可预测性 → 实践含义"在真实论文里的落地

| 链条步骤 | 真实论文里的做法 | 需要的**最低证据** | 我们对应素材 |
|---|---|---|---|
| ① 反直觉现象 | 用一个"人人以为成立"的默认命题开篇（Reversal Curse 的对称性、FormatSpread 的"格式无关"、Localization 的"改知识就改定位处"、Mirage 的"涌现是模型性质"），并**明确写出这个默认命题的出处**（谁说的、被多少工作默认） | 引用 2–4 篇把该默认当真的代表作；给出 1 句话的"如果它不成立会怎样" | "把 harness 里的纠正内化进权重"是被默认可行的（PATH-GRPO、ASSAY、Harness Training 等都在做） |
| ② 机制解释 | 不停在"它不 work"，而是给出**可被独立检验的中间变量**（Clever Hans cheat、indecipherable token、clipping 偏置、per-token 错误率的非线性变换、失败模式分布） | 每个机制**一个可量化指标** + **一个消除/诱导该机制的干预**（B/F/M/P 全部做了） | 机制指标：login 报错率 97.8%→24.7%；每修一环暴露下一环 |
| ③ 定量规律 | 把现象写成**随某个轴变化的曲线或阈值**，而不是单点对比（FormatSpread 的 spread 分布、Illusion of State 的"最小深度 vs 序列长度"、RL-beyond-base 的 pass@k 曲线） | 至少一个**连续轴**（规模 / 干预强度 / k / 序列长度 / 数据量）与分布或阈值，而不是两组均值 | 三级干预阶梯；8 遍 SFT 的翻转率曲线 |
| ④ 可预测性 | 提出一个**训练前可算的量**，并证明它能预测结果（LESS 的影响分、IFD、GradAlign 的初始化分数、RL-beyond-base 的 pass@k 作为边界度量） | 预测效度（rank correlation / AUC / 阈值命中）、**可靠性预实验**、与随机/启发式基线比、**跨模型迁移列** | $\ell=-\log\pi_{\theta_0}(a^\star)$ 与动作长度 $L$；17/17 首 token argmax 未翻转 |
| ⑤ 实践含义 | 给出**可操作建议 + 适用边界**（Physics 3.1 的"预训练期重写低频数据"、False Promise 的"别在 finetuning 灌新知识"、INLAY 的"benchmark 缺负例"、FormatSpread 的"报告格式分布而非单点"） | 明确写"在什么条件下不要这么做"、以及"什么情况下结论不适用" | 训练前用 $\ell$ 筛掉不可内化的状态；harness 侧优先做提示而非拦截（与 raw_literature_protocols 的 HAD 教训一致） |

### 2.2 Abstract 的常见写法（归纳自上述 12 篇的 abstract/intro 首段）【推断 + 原文对照】
1. **一句领域默认**（"X 被广泛认为……"）；
2. **一句反直觉观察 + 一个数字**（FormatSpread: "up to 76 accuracy points"；Spurious Rewards: "21.4% vs 29.1%"；RL-beyond-base: "boundary unchanged"）；
3. **一句机制**（"we show this is because …"）；
4. **一句范围限定 + 实践含义**（"在 … 条件下成立；因此实践者应 …"）。
> 注意 False Promise 的审稿人明确反对"摘要把风格模仿写成纯负面"，因此**摘要里必须同时写出"什么没变"和"什么变了"**。

### 2.3 Introduction 的常见骨架（5 段，几乎每篇都是这五段）
1. **默认命题与其重要性**（含"如果它错了会怎样"）；
2. **已有解释的不足**（"现有工作把 X 归因于 Y，但没有测 Z"）；
3. **本文的观察/替代解释**（一到两句，可证伪）；
4. **测量工具或设定**（我们需要一个能把中间变量变成可测量量的设定——合成任务、oracle、交换干预、pass@k）；
5. **贡献清单**（编号 3–5 条，每条对应后文一个表/图）+ **一句范围声明**。

### 2.4 Method/实验节的组织手法
- **"Result k" 编号制**（Physics 3.1）：多个小而确定的发现并列，审稿人容易逐条核对。
- **"机制 → 指标 → 消除性干预"三联制**（Pitfalls of NTP）：每个机制都必须有"把它拿掉/加上，看结果是否按预测变"。
- **"算 ceiling 而不是比基线"制**（INLAY）：当结论是"没希望"时，用 oracle 上界把"没希望"变成**精确的数字**（0.00 点）。
- **"预注册 + 闸门 + append-only 目录"制**（2609.34292）：当结论是负的，用纪律本身作为方法学贡献。
- **"范围/负面对照"制**（Spurious Rewards §3）：把"只在某族成立"写成发现，并给出**为什么**（先验分布不同）。

### 2.5 表格与图的常见分工
- **表 1**：主结果（现象是否存在），带标准差/CI，含随机基线与"什么都没做"的基线；
- **表 2**：机制指标（证明中间变量动了），常配"每条件一行"或"每模型一列"；
- **表 3**：消融/干预（把机制拿掉或加上）；
- **表 4**：范围与负面对照（其他模型族/其他任务/其他规模）；
- **图 1**：现象的分布或曲线（不是均值条形图）；**图 2**：机制与结果的联合图（双轴或散点）；**图 3**：预测器的散点 + 决策边界。

---

## 3. 广度：这类论文需要多少模型/数据集/设置才站得住

从已读论文归纳（括号内为出处）：

| 维度 | 典型区间 | 理由（来自论文本身） |
|---|---|---|
| **模型** | 3–10 个，跨 **2–3 个族**，同族内 **2–3 个规模**（FormatSpread 6 个含 70B + instruct 变体 + API 模型；Spurious Rewards 10 个跨 3 族；LESS 3 个；Physics 3.1 3 个规模 + 2 架构 + BERT） | 只用一个模型会被读成"该模型的怪癖"；只用一个族会被读成"该族的先验"（2609.34292 的跨族教训）；同族规模轴是回应"规模效应"质疑的最低配置 |
| **数据集/任务** | 1 个**最小可控合成任务** + 1–3 个真实任务/域（Pitfalls: path-star + 算术；Physics: bioS + bioR；RL-beyond-base: 数学/代码/视觉 3 域；INLAY: 3 数据集 × 3 条件 = 9 格） | 合成任务给因果力，真实任务给外部效度；"只有 NQ 一个数据集"是 False Promise 被点名的弱点 |
| **条件/设置格子** | 6–12 个格子是常态（INLAY 9 格；ASSAY 8 设置；FormatSpread 53 任务 × 10 格式 × 2 shot） | 负结果需要"在多少种合理设置下都不成立"的覆盖，否则是"你没调好" |
| **种子** | 训练侧 3 个种子是**硬门槛**（2609.34292 用 3 种子 + 3σ 闸门；LESS 报标准差）；评测侧用 bootstrap/McNemar（TRM 20 donors + bootstrap；INLAY 精确 McNemar 并报告不一致对数） | raw_literature_protocols.md 已记录同类工作的种子缺失是普遍缺陷；我们若做到 3 训练种子 + 配对 bootstrap，是相对优势 |
| **干预臂** | 每个机制 claim 至少 1 个**消除/诱导臂**（Pitfalls 2 个；Spurious Rewards 2 个方向；INLAY 1 个构造条件；MAST 2 类干预） | 没有干预就只有相关，审稿人会说"机制是编的" |
| **上界/正对照** | 负结果论文普遍提供 1 个"天花板"或 1 个"能动的正对照"（INLAY 的 oracle；MAST 的 +15.6%；RL-beyond-base 的蒸馏扩展边界） | 证明"指标本身可动 / 我们的干预不是单纯做坏了" |

**一句话结论【推断】**：一个"现象 + 机制 + 预测器"的 ICML 级分析论文，最低配置约为 **3 个模型（跨 2 族、含同族 2 规模）× 2 个任务域 × 6–9 个条件格子 × 3 个训练种子 + 1 个机制干预臂 + 1 个天花板/正对照**；低于这个量级时，必须用"预注册 + 精确检验 + 效应量闸门"来补。

---

## 4. 真实审稿意见里对分析型论文的攻击点（OpenReview，已核实）

### 4.1 The False Promise of Imitating Proprietary LLMs（ICLR 2024，forum Kz3yckpCN5，收集到 4 条 review，评分 6/8/6/8）
1. **稻草人**："标题隐含的假设（只要模仿输出就能追平）并不是社区的普遍理解"——**我们的 claim 不能把对手说成傻子**。
2. **基线模型太弱太小**："用的是 llama-1-13b 而不是 llama-2-13b-chat；模型很小；**不确定结论能否推广到更大模型**"——**规模质疑的原话**。
3. **能力覆盖太窄**："只测了事实性与毒性，推理、校准、创造性都没测；能力定义太窄限制了结论"。
4. **人类评估的可信度**："Fleiss' kappa？每人每题花多久？是否允许拒答？激励是否惩罚乱选？否则'人类偏好是因为风格'只是猜测"。
5. **解码参数没报**（"This is not addressed post-rebuttal"）。
6. **IRB / 伦理审批**。
7. **单一数据集支撑一个子结论**（局部模仿可行性只在 NQ-synthetic 上验证）。
8. **摘要过度负面**："适量的风格模仿本身是有益的，摘要应更准确"。

### 4.2 FormatSpread（ICLR 2024，forum RIu5lyNXjT，收集到 3 条 review + meta，评分 6/6/8）
1. **任务类型过窄 → overclaim**："主要证据来自分类任务，未覆盖长文本生成；要么补实验，要么明确限定在分类任务"。
2. **混淆因素**："格式差异是唯一因素吗？in-context 内容长度、不同 tokenizer 呢？"
3. **"反直觉结论需要更深入分析"**："很难预测具体任务的敏感性；应该分析**哪类任务**更易受影响，而不是只做敏感性度量"——**只测量不解释会被扣分**。
4. **统计呈现**："除了 max−min，还要报标准差；图上直接标 Pearson"。
5. **设定覆盖**：bandit 形式假设二元奖励；多轮对话场景未覆盖（**对我们是优势**：agent 多轮设定正是我们的主场）。

### 4.3 归纳：分析型论文最常被扣分的 6 类【推断，基于上述 8 条真实 review + 各论文自设的 Limitations】
(1) 范围过宽的 claim；(2) 规模/基线过弱；(3) 混淆因素未控；(4) 只测量不给机制/不给"哪类样本更易受影响"；(5) 统计与不确定性呈现不足；(6) 人类/自动评审工具本身不可信。

---

## 5. 针对我们处境的具体建议

### 5.1 Claim 怎么写（既诚实又不显得小）
**建议的主 claim 形态（三句话）**：
1. *现象*：在 4B 的 agent 上，harness 侧的三级干预（建议 / 动作前拦截 / 拦截+信息注入）**都能显著移动机制指标**（例：login 报错率 97.8%→24.7%），但**任务级修复率停在 0–1%**——每修好一环就暴露下一环；我们把这条链量化到每一环。
2. *机制 + 预测*：内化失败可以在**训练前**预测——$\ell=-\log\pi_{\theta_0}(a^\star)$ 与动作长度 $L$ 划分出"可内化 / 不可内化"两个区域；17/17 个状态的首 token argmax 在 8 遍 SFT 后**从未翻转**，说明梯度信号在正确的 token 上几乎为零。
3. *范围与含义*：结论限定在 **4B、该失败类、SFT/LoRA 内化**这一格；它**不**否认更大模型在同一 benchmark 上的正收益（我们把那些结果当作"壁垒随规模移动"的证据而不是反例），并给出实践建议：训练前用 $\ell$ 筛状态，harness 侧优先做提示而非硬拦截。

**写法上的四条具体技巧**：
- **把"小"写成"精确"**：不说"我们发现内化很难"，说"我们把内化失败定位到一个**训练前可算的量**，并给出它的决策边界与失效条件"。可预测性比幅度更能撑起贡献（LESS/IFD/GradAlign 都是靠"可预测"而非"提升大"立足）。
- **不要稻草人**（真实 review 原话）：显式承认"已有工作在 9B–27B 上取得 14.0→78.6、4.2→69.4 的正收益"，并说明本文与它们**不冲突**：它们移动的是任务分，我们问的是"权重是否吸收了纠正动作"。
- **摘要同时写"什么变了/什么没变"**：机制指标变了、任务分没变；这正是 False Promise 的"矛盾即发现"结构。
- **一句"什么会推翻我们"**：例如"若在同族 8B/14B 上 $\ell$ 的决策边界不移动且翻转率显著上升，则我们的机制解释需改为'规模改变了可内化集合的大小'而非'改变了壁垒位置'"。

### 5.2 负结果要配什么才成为贡献（八件套，按优先级）
1. **仪器**：能对每个状态执行"有/无干预"的**配对反事实**并逐动作打分的装置（INLAY 的做法；ASSAY 已把"分歧状态 + 配对反事实 + held-out 序列检验"变成标准，我们必须引用并对齐）。
2. **天花板**：算 oracle 上界——"即使每个状态都选到最优干预，任务级修复率的上界是 X"。若上界接近 0，这是**比负结果更强的结论**（INLAY 的 0.00 点）。
3. **机制指标链**：每一环的错误率 + 修好一环后下一环的占比（MAST App H.3 的先例）。
4. **预测器 + 效度**：$\ell$、$L$ 的散点/决策边界、held-out 状态上的预测命中率、与"随机选状态""按动作长度选""按干预类型选"三个基线对比。
5. **消除/诱导性干预**：把机制拿掉或加上（如：直接把正确动作的 token 概率注入/替换 logits；或把首 token 从 argmax 换成采样，看翻转是否发生），结果按预测变化才叫机制。
6. **正对照**：一个**确实能把任务分拉起来**的设置（更大的模型、或 oracle 级 harness、或别人方法在该 benchmark 上的公开数字重跑），证明"任务级指标不是坏的"。
7. **外部复现签名**：在**非我们训练的 checkpoint** 上复现同一机制签名（TRM 的做法）。
8. **纪律**：预注册主对比与判定闸门、append-only 结果目录、公开负结果与 bug（2609.34292 的做法；也是我们相对同类工作的差异化）。

### 5.3 规模依赖实验（4B vs 8B/14B）如果显示壁垒随规模移动，论文该怎么调整定位
先做**同族阶梯**（Qwen3-4B/8B/14B：同 tokenizer、同数据配方），避免把族差异当规模差异（2609.34292 的"scale story was a family story"）。然后按三种情形分别定位：

- **情形 A：阈值不随规模移动，但可内化状态的比例上升** → 最理想。定位为"**壁垒是状态-动作对在 base policy 下的性质，不是规模性质；规模只改变有多少状态落在阈值之上**"。论文变成"一个尺度不变的相图"，实践含义是"训练前用 $\ell$ 决定预算该投在 harness 还是权重"。这是最强的版本。
- **情形 B：阈值随规模移动（壁垒消失）** → 定位为"**内化壁垒是一个随规模移动的相边界，我们给出它的位置与移动方向**"，并明确写"我们的负结果在 4B 成立，在 8B/14B 不成立"，把负结果降级为"边界定位"而不是"不可能"。此时**必须**把 $\ell$ 的预测效度跨规模验证（同一 $\ell$ 阈值在不同规模上的命中率），否则会退化成"小模型不行"的平凡结论。
- **情形 C：$\ell$ 与结果无关或关系随规模反转** → 说明"注册的序参量选错了"（2609.34292 的 Pythia 阶梯教训）。此时应把论文重心移到**机制链 + 天花板**（不依赖 $\ell$），把 $\ell$ 作为诚实的否证结果报告——这仍然可发表，前提是按预注册纪律处理。

**无论哪种情形，都必须做的两件事**：(i) 报**度量伪影**的可能性（INLAY 的教训：更大模型更常拒答，substring 类指标把拒答与答错同分，导致规模比较系统性低估大模型）；(ii) 说明"大模型的公开正收益是在**不同干预形式/不同训练算法**下取得的"，避免被当成直接反例。

### 5.4 最容易被审稿人攻击的三点 + 预先防守

**攻击 1："这只是 4B 太弱 / 你的 SFT 配方不行"（真实 review 原话级）**
- 防守 a：**同族规模阶梯** + 报告 $\ell$ 的阈值是否随规模移动（见 5.3）。
- 防守 b：**机制层面的解释而不是配方层面的辩解**——17/17 首 token argmax 在 8 遍 SFT 后从未翻转，意味着正确 token 上的梯度信号近似为零；这是与学习率/LoRA rank 无关的结构性事实（配一个"把 SFT 换成更强配方（更高 rank、全参、更多 epoch）的对照格"来证明翻转率不变）。
- 防守 c：显式引用并讨论 9B–27B 的正收益工作，说明它们与本文**不同格**（干预形式/训练算法/规模）。

**攻击 2："别人用 RL + 提示剥离在 4B 上就拿到了正收益（PATH-GRPO，ICLR 2027：4B AppWorld Test-Challenge SGC +13.2）"**【仅摘要】
- 这是**最危险**的一条，因为它是同 benchmark、同规模、正结果。
- 防守 a：**限定训练算法**——我们的 claim 写成"用 SFT/LoRA 把单个纠正动作内化进权重"，并解释为什么这与"从 restart 状态出发、用组相对优势做 RL、且更新前剥离提示"是不同问题。
- 防守 b：**用 $\ell$ 去解释他们的成功**——检验他们取得增益的那些状态是否恰好落在低 $\ell$（可内化）区域。若是，我们的结果反而**解释了**他们的方法为什么有效（"RL 只在 $\ell$ 低的格子里有信号"），这会把威胁变成支撑。
- 防守 c：若预算允许，跑一个最小 RL 臂（提示剥离 + 组相对优势）作为对照格，并在同一批状态上报告 $\ell$。

**攻击 3："机制指标动了但任务分没动 = 你的干预只是没做好 / 任务级指标太粗"**
- 防守 a：引用 MAST 的同构先例（同一模型只改 workflow/prompt 最多 +15.6%，且失败模式未全部解决、完成率仍低），说明"机制动、任务不动"是可发表的现象。
- 防守 b：**算天花板**（INLAY 式）：把每一环都换成 oracle 后的任务级上界，证明瓶颈确实在别处。
- 防守 c：**正对照**：证明任务级指标可动（大模型 / oracle harness / 公开数字重跑）。
- 防守 d：**错误类分布随干预的变化**（每修一环暴露下一环），并说明"我们的干预阶梯在第 k 级之后遇到的错误类已经不属于该干预形式能覆盖的范围"——把"没修好"写成"边界清晰"。

**附加攻击（低概率但致命）：新颖性**——ASSAY（2612.17171）已经把"在分歧状态上做配对反事实 harness 编辑 + held-out 序列检验"做成方法并取得正收益；ICLR 2027 的 "Harness Training"（OpenReview forum 9MEy7m0jWc）已经把 harness 演化框架化为"Harness-SFT / Harness-RL"的后训练视角并取得正收益。
- 防守：**我们的对象是权重而非 harness**；我们的贡献是"内化可行性的预测器 + 机制链 + 天花板"，而不是"更好的 harness 编辑算法"。必须在 related work 里显式区分，并把他们的正结果当作"harness 层可以移动行为，但权重层内化有独立壁垒"的对照。

### 5.5 广度上我们目前缺什么（对照第 3 节）【推断】
- 模型：只有 4B → 至少补 8B/14B（同族），最好加一个**不同族**的 4B（如 Llama-3.2-3B 或 OLMo2-7B 级别）做"不是该族先验"的检验（Spurious Rewards 的做法）。
- 状态数：17 个状态对"预测器"太少；建议扩到 dev-val 全部失败状态，并用 bootstrap 报预测命中率区间。
- 任务域：AppWorld 一个域 → 至少加一个不同形态的环境（如 WebShop/ScienceWorld 类，ASSAY 用的四个环境）以支撑"不是该环境特性"。
- 条件格子：三级干预 × {机制指标, 任务指标} × {2 规模} × {3 种子} ≈ 36 格，属于第 3 节区间内。

---

## 6. 信息缺口（本次调研未能覆盖或未能核实的）

1. **venue 未核实**：2309.14316（Physics 3.1）、2411.19819（GradAlign training-free）、2503.13657（MAST）、2506.10947（Spurious Rewards）、2608.26292、2609.34292、2612.19236、2612.17171 的会议归属未在 arXiv comment 或 OpenReview 中确认。
2. **只读了正文，附录多数只看小节标题**：Reversal Curse 的 App B.3 scaling 实验具体数值、RL-beyond-base 的 App C.4 perplexity analysis（对我们 $\ell$ 最相关）、LESS §6.1 的具体数字、MAST App I 的开源模型分析、Physics 3.1 脚注中被 HTML 吞掉的 bioS 人数规模——**这些需要回原文核实后再引用**。
3. **审稿意见样本很小**：只拿到 2 篇（ICLR 2024）共 7 条 review；`/notes?forum=` 被 403 拦截，`/notes/search` 只能按关键词命中，**可能漏 review**。第 4 节的归纳因此带抽样偏差，不能当作"审稿人分布"。
4. **没有 ICML/NeurIPS 2026 的分析型论文审稿意见**（OpenReview 上 ICML 2026 多数已归档、ICLR 2027 审稿未公开），因此"2026 年最新审稿口味"缺一手数据。
5. **未核实我们的数字**：97.8%→24.7%、17/17、8 遍 SFT、14.0→78.6 与 4.2→69.4 等均按用户描述引用，未在项目文件中核对。
6. **未做实验设定的重复调研**（按任务要求交给已有的 `raw_literature_protocols.md`）；本报告的广度建议与该文件的种子/统计条款一致，但两者的具体阈值未交叉核对。
7. **两个竞争工作的细节未知**：ASSAY 与 ICLR 2027 "Harness Training" 只读到摘要；它们是否也报告"机制指标动、任务指标不动"或是否也提出训练前预测量，需要读全文后再定 related work 的写法。
8. **未检索非 arXiv/OpenReview 渠道**（NeurIPS/ICML proceedings、blog、talk），可能漏掉 2026 年的纯会议论文。

---

## 7. 可直接套用的论文骨架

### 标题（三个候选）
1. *Where Harness Corrections Go: Mechanism Metrics Move, Task Success Does Not, and a Pre-Training Predictor of Internalizability at 4B*
2. *The Internalization Barrier: Predicting Which Corrective Actions Survive Fine-Tuning in Small Tool-Use Agents*
3. *Every Fix Reveals the Next: A Mechanism-Level Account of Why Harness Interventions Do Not Transfer into Weights*

### Abstract（三句话）
1. 在 4B agent（Qwen3-4B + LoRA，AppWorld）上，三级 harness 干预（建议 / 动作前拦截 / 拦截+信息注入）都**显著移动机制指标**（login 报错率 97.8%→24.7%），但任务级修复率仅 0–1%：每修好一环就暴露下一环。
2. 我们证明这种"内化失败"**可在训练前预测**：$\ell=-\log\pi_{\theta_0}(a^\star)$ 与动作长度 $L$ 划分出可内化区域；17/17 个状态的首 token argmax 在 8 遍 SFT 后从未翻转，且这一结论在 …（干预/替换/注入实验）中按预测变化。
3. 结论限定在 4B、该失败类与 SFT 内化；更大模型的公开正收益与本文不冲突，反而界定了壁垒随规模移动的位置。实践含义：训练前用 $\ell$ 分配"改 harness"与"改权重"的预算。

### Introduction（五段）
1. **默认命题**：harness 干预被默认可以内化进权重（引用 PATH-GRPO / ASSAY / Harness Training / 我们自己的 proposal），并说明若不成立的后果（harness 与权重协同设计的整条路线会误配预算）。
2. **已有解释的不足**：已有工作只报任务分与"哪些组件有用"，没有测**中间变量**，也没有问"权重是否真的吸收了纠正动作"。
3. **本文观察 + 替代解释**：机制指标动、任务分不动；我们提出"纠正动作在 base policy 下的先验概率决定了它能否被 SFT 内化"。
4. **测量设定**：AppWorld + 可重置状态 + 逐状态配对反事实（有/无干预）+ 三级干预阶梯 + 训练前量 $\ell$；说明为什么这个设定能把"内化"变成可测量量。
5. **贡献清单（4 条）+ 范围声明**：机制链；天花板/上界；预测器 $\ell$ 与其效度；规模阶梯与边界定位。范围声明必须写明模型、失败类、训练算法，以及"什么会推翻我们"。

### Method（三节）
1. **§3 干预阶梯与机制指标**：三级干预的形式化定义（建议 / 动作前拦截 / 拦截+信息注入）、每个机制指标的定义与测量协议、状态重置与配对反事实（引用 ASSAY 的分歧状态做法）。
2. **§4 训练前预测量**：$\ell=-\log\pi_{\theta_0}(a^\star)$ 的序列级定义与长度归一化、$L$ 的定义、$\ell$ 的可靠性预实验（两次独立估计的一致率/Pearson）、决策边界的估计方式。
3. **§5 内化协议与天花板**：SFT/LoRA 内化协议（epoch、rank、seed ×3）、翻转判据（首 token argmax、top-k 概率质量、整动作似然）、oracle 上界的计算方式（每个状态取最优干预后的任务级上界）。

### Experiment（五张表/图）
- **表 1｜干预阶梯 × 双指标**：行 = 三级干预 + 无干预 + 随机干预对照；列 = 机制指标（各环错误率）与任务级修复率，**每格带配对 bootstrap 95% CI**。→ 证明"机制动、任务不动"。
- **表 2｜瓶颈链与天花板**：每级干预后剩余错误类的分布（修好一环→下一环占比）+ oracle 上界 + 正对照（大模型/oracle harness 的任务分）。→ 证明不是干预做得差。
- **表 3｜$\ell$ 的预测效度**：held-out 状态上 $\ell$/$L$ 对"是否翻转/是否内化成功"的预测（命中率、AUC、rank correlation），与三个基线（随机、按 $L$、按干预类型）对比；含 $\ell$ 可靠性预实验与替换/注入干预的结果。→ 证明机制与可预测性。
- **表 4｜规模与族**：Qwen3-4B/8B/14B（同族）+ 1 个异族 4B；列 = $\ell$ 分布、翻转率、阈值位置、任务级修复率；明确标注"阈值是否移动"。→ 回应规模质疑并定位边界。
- **图 1｜相图**：横轴 $\ell$，纵轴 $L$，散点 = 状态（实心 = 内化成功、空心 = 失败），叠加决策边界与不同规模的边界位移。**图 2｜阶梯瀑布图**：每级干预后各错误类占比的变化 + 任务分折线（双轴）。→ 一图讲完"每修一环暴露下一环"。

### 写作纪律清单（提交前自检）
- [ ] 摘要同时写"什么变了 / 什么没变"（避免 False Promise 被扣的"过度负面"）。
- [ ] 每个机制 claim 都有"消除/诱导性干预"结果。
- [ ] 每个对比都有配对 bootstrap CI 或精确检验，并报不一致对数。
- [ ] 3 个训练种子；评测侧解码协议写死。
- [ ] 有正对照证明任务级指标可动；有 oracle 上界证明瓶颈在别处。
- [ ] 范围声明含模型、失败类、训练算法；related work 显式区分 ASSAY / Harness Training / PATH-GRPO。
- [ ] 预注册主对比与判定闸门；负结果与 bug 一并公开。

---

## 附：本次调研涉及的关键外部资源（arXiv id）

现象+机制：2309.12288、2403.06963、2309.14316、2310.11324、2404.08819、2506.10947、2504.13837
诊断量/预测器：2402.04333、2411.19819、2308.12032、2303.14186
负结果/失败模式：2305.15717、2304.15004、2301.04213、2503.13657
2026 新范式：2608.26292（oracle ceiling）、2609.34292（预注册负结果）、2612.19236（state-swap 机制）
竞争风险：2612.17171（ASSAY）、2612.32529（PATH-GRPO，ICLR 2027）、OpenReview forum 9MEy7m0jWc（Harness Training，ICLR 2027）

项目内相关文件（绝对路径）：
- `/home/work/cjy/MSH-github/ducc_review/raw_literature_protocols.md`（26 篇相关工作的实验设定调研，与本文件互补）
- `/home/work/cjy/MSH-github/ducc_review/analysis_2026-12-22.md`、`/home/work/cjy/MSH-github/ducc_review/novelty_synthesis_2026-12-23.md`（我们的素材与新颖性上下文，本次未逐条核对）
