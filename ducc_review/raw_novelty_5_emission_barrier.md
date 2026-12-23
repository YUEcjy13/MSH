# raw_novelty_5_emission_barrier —— "发射壁垒"（emission barrier）的新颖性与前例调研

调研日期：2026-12-23。任务：判断"把纠正动作 $a^\star$ 内化进小模型能否成功，可以在训练前由序列级发射分数 $\ell=-\log\pi_{\theta_0}(a^\star)$ 与动作长度 $L$ 预测"这一组主张的新颖性，并回答 5 个指定核查方向。

**方法与检索覆盖（决定本报告"未找到"类结论的可信度）**
- 本机 WebSearch/WebFetch 不可用。用 `curl` 走代理查 arXiv API（`export.arxiv.org/api/query`，**仅元数据**：标题/摘要/注释），本轮约 45 条 query（`abs:`/`ti:`/`all:` 短语组合）。
- 抓 arXiv HTML 全文并核对数字，本轮 **6 篇**：`2611.38437`、`2605.30070`、`2611.16736`、`2612.00901`、`2402.12170`、`2308.12032`。
- **OpenAlex 与 Semantic Scholar 匿名 API 本轮均被限流（429）**，Bing 经代理无法解析。**因此本轮没有全文级检索**，"文献里没有人做过 X"只覆盖 arXiv 元数据 + 上述 6 篇全文 + 前四轮已核实的约 30 篇全文。
- 已先读：`ducc_review/raw_novelty_2_feasible_region.md`（已判定"序列级发射门控"作为**门控量**新颖）、`raw_novelty_1_ladder.md`、`raw_training_recipes.md`、`novelty_synthesis_2026-12-23.md`。本报告**不重复**前轮已做的 WebKD / CoT-Proxy / HiLL / HAD / OG-OPD / AR-OPD / SKALD / JudgeMix 核对，只在 §5 用它们的已核实数字做"是否重述"的判断。
- 本轮**新增的关键发现**：`2402.12170`（perplexity curse）与 `2612.00901`（Lost After the First Sentence）已经把"per-token 似然降到接近 0 但模型仍发不出"这个**核心现象**发表了；`2611.38437` 与 `2605.30070` 已经把"训练前预测"这个**动作**做了。**这两条是本 idea 的最大风险，见 §4。**

标注：**【已核实全文】**= 本轮抓到 arXiv HTML 并核对到原句/原表；**【前轮全文】**= `raw_novelty_2_feasible_region.md` 已核实，本轮未重核；**【仅摘要】**= 只核到 arXiv 摘要；**【本地笔记】**= 项目内已有精读笔记；**【推断】**= 我的推理，不是论文结论。

---

## 0. 结论速览

| 我们的主张 | 判断 | 最接近的已有工作 | 风险 |
|---|---|---|---|
| **1. 经验律 $P(\text{emit})=e^{-\ell}$，$\ell$ 训练前可测；与发射阈值的差距随 $L$ 增长；首 token argmax 多遍 SFT 后从不翻转** | **"$P(\text{emit})=e^{-\ell}$" 是定义不是经验律（会被直接打回）；真正的经验内容（可训练窗口 + 首 token 不翻转）= 增量偏新颖，但核心现象已被 perplexity curse 抢先** | `2402.12170`（perplexity curse：文档 PPL≈1.00 但抽取 EM 从 40.9 掉到 6.3；"longer training does not solve"；7B/13B/70B 都有）、`2612.00901`（首句 97% vs 后句 53%；给对前文 96%）、`2611.19135`（margin 正则确实能翻 argmax） | **高**。必须把机制与 perplexity curse 的 prefix 依赖**用实验区分**，并把"经验律"改写成"可训练窗口" |
| **2. 训练前诊断：用 $(\ell,L)$ 预测内化可行性，不用训练；留出状态验证** | **增量（动作已被做过，量与用途未被占）** | `2611.38437`（训练前预测"哪些序列会被记住"，base 模型 6 维特征，ROC-AUC 0.900–0.999，Qwen 0.5B–14B 标度律）、`2605.30070`（初始师生 gap 线性预测最终增益，R²=0.949/0.996，LOO-CV，Qwen3 0.6B–8B 规模不变） | **高**。"训练前预测 + 留出验证 + 规模阶梯"三件事都已有完整先例。我们的新意只能是"预测量换成指定动作的序列级 NLL，目标从连续增益换成硬壁垒" |
| **3. 规模依赖：壁垒随模型规模如何移动（4B vs 8B/14B）** | **增量，且预期方向已被文献指出** | `2611.38437`（记忆率 $\propto N^{0.39}\sim N^{0.83}$）、`2611.01564`（更大的模型记忆**更快**，需要更少重复）、`2402.12170`（7B/13B/70B 仍有位置偏置；D-AR 13B > AR 70B）、`2611.06062`（0.6B–8B 文本损失降 0.60–1.45 nats/token 但阅读理解不变） | 中高。"更大模型更容易记住"不是我们的发现；我们只能主张"在 agent 修复动作上、以 nats 口径实测移动量" |
| **4. 建设性检验：分叉点加权能否翻转首 token** | **新颖（作为检验），但已有三种现成机制可直接借用** | `2611.19135`（top-1/top-2 gap hinge，GSM8K token flips −35%，代价 1.3–2.9 点；surviving flips 的 gap 中位数 0.125 不变）、`2610.19685`（SRP-SFT：在**teacher-forced prefixes** 上对非目标 top-K margin 做 hinge）、`2611.04632`（SPFT：特权信息先验做 token 加权）、`2611.16736`（序列级损失**无下界**，直接优化发射是病态的） | 中。风险不是被抢，而是"做出来发现能翻转"→壁垒主张被削弱；或"做不出来"→只是一个负结果 |
| **5. 路由含义：该内化还是该外化，可由 $(\ell,L)$ 事前判定** | **问题表述已被占，判据未被占** | `2611.19700`（ICL vs GRPO vs SDPO，AppWorld，Qwen3.5-9B：ICL 28.8%→49.4%，+GRPO 51.6%，SDPO 混杂）、`2612.21547`（BubbleTune：Qwen3-32B 上把经验内化进 LoRA，AppWorld 27.2%→33.4%）、`2608.22339`（BASM：AppWorld 外部化 +23.8%）、`2611.26361`（弱模型从 199 条 guideline 只到 51.2%，从 ~29 条子集到 55.4%） | 中。必须写成"给已有分工一个训练前判据"，不能写成"提出内化/外化分工" |

**一句话总判断**：这组发现**不是**"已被做过"，但**"per-token 似然不能预测能不能发出"这个现象层面已被 2024 年的 perplexity curse 抢先，"训练前预测"这个动作层面已被 2026 年两篇抢先**。能立住的位置是三件事的组合：① **量纲**（序列级 nats × 长度，作为**门控**而非排序，前轮已判定新颖）；② **17/17 首 token argmax 从不翻转，且 prefix 训练/推理完全一致**（这条能把自己与 perplexity curse 的 prefix 依赖机制切开，是本轮最重要的可救点）；③ **在 agent 修复动作这个新对象上实测可训练窗口**。

---

## 1. 逐方向核查

### 1.1 方向一：训练前预测微调/蒸馏成败

#### (A) `2611.38437` — *Predicting Memorization Before Fine-Tuning Language Models*（2026-11-28）【已核实全文】

**这是贡献 2 与 3 最危险的先例**：它已经做了"训练前、只用 base 模型特征、预测**某个具体序列**会不会被模型学会（并逐字发出）"，而且已经在 Qwen-2.5 0.5B–14B 阶梯上给了标度律。

- **设定**：base 模型 $M$、微调集 $d$；对每个序列 $x$ 用**未修改的 base 模型**算特征向量 $f(x;M)$；标签 $y_x$ = 微调后是否被"记住"。分类器在**一次**微调运行的标签上训练，预测**未来**运行会记住哪些序列。
- **"记住"的定义**（discoverable memorization，Carlini et al. 2023 / Nasr et al. 2025）：给前 50 token 作 prefix，**贪心解码**后 50 token，完全匹配才算记住。并做 contamination-removed：base 模型已能逐字复现的序列被剔除。
- **6 个特征**：
  - 文本：zlib entropy（可压缩性）；
  - loss（只需前向）：**perplexity** $\text{PPL}(x)=\exp(\frac1T\sum_t-\log p_\theta(x_t|x_{<t}))$、**per-token loss variance** $\text{Var}_t[\ell_t]$;
  - 梯度（需反向）：梯度范数、**one-step 绝对 loss 变化** $\Delta\mathcal{L}(x)=\mathcal{L}(\theta,x)-\mathcal{L}(\theta-\eta\nabla\mathcal{L},x)$、**one-step 相对 loss 变化** $\Delta\mathcal{L}_{\text{rel}}=\Delta\mathcal{L}/\mathcal{L}$。单步 GD，$\eta=2\times10^{-5}$，每条序列都从同一 base 权重出发、测完丢弃。
- **关键数字（Table 1，Pythia-1.4B，5-fold CV ROC-AUC，去重设定）**：

  | 数据集 | 记忆率 | Text | Loss | Grad | All |
  |---|---|---|---|---|---|
  | FineWeb | 0.015% | 0.615±0.039 | 0.962±0.001 | 0.996±0.003 | 0.997±0.004 |
  | PG-19 | 0.053% | 0.603±0.024 | 0.995±0.001 | 0.999±0.000 | 0.999±0.000 |
  | OpenWebMath | 0.31% | 0.738±0.006 | 0.927±0.002 | 0.950±0.004 | 0.983±0.002 |
  | The Stack | 2.56% | 0.633±0.001 | 0.897±0.003 | 0.932±0.001 | 0.944±0.000 |
  | WildChat | 4.09% | 0.777±0.004 | 0.865±0.005 | 0.822±0.006 | 0.900±0.001 |
  | Enron | 4.59% | 0.657±0.004 | 0.970±0.001 | 0.980±0.002 | 0.985±0.001 |

  三个微调 seed 的标准差 ≤0.003。
- **跨模型迁移**（Table 7，六个数据集平均）：跨模型 AUC **0.924** vs 域内 0.964；loss 特征 0.924（域内 0.942）、梯度特征 0.907（域内 0.946）、文本特征 0.69–0.72。原文："the signals that determine what sequences get memorized are largely shared across architectures"。
- **跨规模**：Qwen-2.5 0.5B–14B，CV AUC 保持 0.81–1.0（7B/14B 下降）。
- **标度律（§7，Table 8）**：记忆率 $m\propto N^b$；FineWeb $b=0.83$、The Stack $b=0.43$、WildChat $b=0.39$；95% CI 同时排除 0 和 1；幂律 $R^2=0.89/0.90/0.997$ vs log-linear $0.76/0.82/0.83$；指数在 27 种 seed 组合下的标准差 ≤0.012（FineWeb）、≤0.005（The Stack/WildChat）。"each tenfold increase in model size multiplies the memorization rate by about 2.7× on The Stack, 2.5× on WildChat, and 6.8× on FineWeb"。precision@1% 也随规模幂律上升（$R^2\ge0.97$），recall@1% 下降但幂律拟合差（$R^2$ 0.56–0.83）。
- **"记忆即可学习性"（§5）**：把每条序列分四类——(1) 起始 loss 低（**per-token loss < 0.1**，此时 BLEU≥0.75）；(2) 起始 loss 高 + 单步下降快；(3) 起始 loss 高 + 下降中等；(4) 起始 loss 高 + 下降慢（最难预测）。The Stack / OpenWebMath / FineWeb / PG-19 上被记住的序列 39–78% 属于"下降快"，只有 1–10% 属于"下降慢"；WildChat 例外（中等 38–45%、快 25–28%、慢 21–26%），这解释了 WildChat 最难预测。
- **蒸馏设定（附录 A.4）**：Qwen-2.5-7B → 1.5B，forward-KL，The Stack：学生记住 **3.70%**（直接微调 1.5B 为 3.72%）；5-fold CV AUC **0.984**（全特征）/ **0.976**（仅梯度）；recall@10% = 90.7%（直接微调 86.0%）。
- **近似记忆（BLEU≥0.75）**：The Stack 记忆率 7.2%、WildChat 1.9%；AUC 0.960 / 0.931。
- **原文对自身位置的表述**："To the best of our knowledge, none of these works predict memorization in a to-be-fine-tuned target model from base-model features and labels from a single fine-tuning run, before any training of the target."

**它没有做的（= 我们的空间）**：
1. **特征是 per-token 的**：perplexity 按 $1/T$ 归一，loss variance 也是 token 级；**序列长度被实验设计固定为 128 token**（"a sequence length of 128 tokens"）→ **长度维度被完全消掉**。我们的 $(\ell, L)$ 恰好是它消掉的那一维。
2. **用途是审计/排序，不是门控**：报 recall@k / precision@k（"the fraction of the top k% that is truly memorized"），场景是隐私审计，不是"这个动作要不要内化"。
3. **预测量是 6 维分类器**，不是可解释的两参判据。
4. **对象是自然文本/代码/邮件的逐字复现**，不是 agent 修复动作在给定环境状态下的发射；它的标签是"50-token 续写完全匹配"，我们的对象是 40–553 token 的完整动作。
5. **标度律是"记忆率 vs 模型规模"**，不是"发射壁垒（nats）vs 模型规模"。

**对我们的直接威胁**：贡献 3（规模依赖）**在"记忆率随规模幂律上升"这一点上已被占**。我们的贡献 3 必须重新表述为"**壁垒本身（以 nats 计的可训练窗口）**随规模如何移动"，而不是"能不能记住随规模如何变"。

#### (B) `2605.30070` — *A Predictive Law for On-Policy Self-Distillation From World Feedback*（2026-05-28）【已核实全文】

**这是"训练前预测 + 留出验证 + 规模不变"三件事的完整先例**，只是预测量不同。

- **做法**：OPSD（自教师 = 学生 + 特权上下文 $c$，EMA 权重）。目标函数是**学生 rollout 上的 per-token reverse KL**。
- **预测量**：**初始 student–self-teacher gap** = 训练前在验证集上自教师准确率 − 学生准确率（用训练时解码参数）。**"cheap to measure before any training"**。
- **关键数字**：
  - Qwen3-8B：OLS 截距 −0.003、斜率 **1.492**、$R^2=0.949$；Pearson **0.974**（$p=0.001$）、Spearman 0.886（$p=0.019$）。
  - Olmo-3-7B-Instruct：斜率 0.663、$R^2=\mathbf{0.996}$；Pearson 0.998（$p=0.043$）、Spearman 1.0。
  - **留一交叉验证**：$R^2=0.949$ / RMSE 0.016（Qwen3-8B）；$R^2=0.996$ / RMSE 0.003（Olmo-3-7B）。
  - **跨规模**（Qwen3 0.6B/1.7B/4B/8B，固定特权上下文 "Peer Solution + Feedback"）：截距 −0.016、斜率 **1.508**、$R^2=\mathbf{0.977}$；Pearson 0.988（$p=0.012$）、Spearman 1.0。原文："a reliable, **scale-invariant** predictor of final performance gain"。
  - 6 种性质不同的特权上下文（环境反馈 / 同伴解法 / 一般建议）都落在同一条线上 → "the scalar gap alone is a sufficient statistic for final performance regardless of the mechanism that produced it"。
- **它没有做的**：预测量是**任务级准确率差**（结果），不是**指定序列的似然**；预测目标是**连续增益幅度**（线性），不是**可行/不可行的硬壁垒**；没有长度维度；没有门控（它做的是"筛特权上下文配置"）。

**判断**：我们**不能**声称"第一次做到训练前预测"或"第一次在留出数据上验证预测"。我们能声称的是：**把预测量从"结果差"换成"指定动作的序列级 NLL"，把预测目标从"增益幅度"换成"能否内化的硬上界"**。同时它的线性律（gap 越大增益越大）与我们的"ℓ 大 → 内化收益 0"**方向相反**，这个反差本身是很好的立论材料：**结果差大是好事（可学），发射概率小是坏事（发不出）——这两个量不能互相替代。**

#### (C) IFD / DEITA / LESS / NICE / GradAlign / CROPI / Montessori —— 预测量是 per-token 还是序列级？是否用于门控？

| 工作 | 预测量 | 归一化 | 用途 | 与我们的关系 |
|---|---|---|---|---|
| **IFD** `2308.12032`【已核实全文】 | $\text{IFD}_\theta(Q,A)=s_\theta(A)/s_\theta(A|Q)$，其中 $s_\theta(A|Q)=\frac{1}{N}\sum_k -\log P$ 是**按答案词数 $N$ 平均的交叉熵**，$s_\theta(A)$ 是无条件版本 | **per-token，且是比值** → 长度被约掉；**答案固有难度被分母约掉** | **筛选**（取 IFD 高的 10%），阈值 1 用于过滤指令-答案错配 | **这是最有力的一条立论材料**：IFD 按构造把"发出这个答案本身有多难"（$s_\theta(A)$）**除掉了**，所以它对发射壁垒**结构性盲**。原文还说 "Typically the Conditioned Answer Score is always smaller than the Direct Answer Score" |
| **Superfiltering** `2402.00530`【仅摘要】 | 用弱模型算 IFD | per-token 比值 | 筛选 | 声称弱模型的 IFD 与强模型一致 → 与我们"壁垒随规模移动"形成直接对照（IFD 被认为规模不变，我们的 ℓ 被认为规模相关） |
| **DEITA** `2312.15685`【仅摘要】 | complexity / quality / diversity 三维（LLM 打分 + Repr filter） | — | 筛选（6K 样本） | 不涉及似然门控 |
| **LESS** `2402.04333`【仅摘要】 | LoRA 梯度数据库 + Adam 感知的 influence 估计 | — | 排序（targeted instruction tuning） | **不是 training-free**（需要 warmup 训练建梯度库），因此不构成"训练前预测"的威胁 |
| **NICE** `2402.06733`【仅摘要】 | *To Optimize In-Context Examples or Not?* | — | ICL 示例选择 | **与本 idea 无关**（不是数据选择） |
| **GradAlign** `2411.19819`【仅摘要】 | 初始化时 per-sample 梯度冲突 | per-sample | **training-free NAS 的性能推断** | 相邻但对象是架构；"不用训练预测性能"这个动作有先例 |
| **Montessori-Instruct** `2410.14208`【仅摘要】 | local data influence 刻画学生偏好，DPO 训练教师生成数据 | — | 数据合成 | 相对提升 18.35%（Alpaca Eval）/ 46.24%（MT-Bench） |
| **LARK** `2605.30651`【仅摘要，前轮已引】 | learnability factor = 学生**训练损失下降速率** + $\chi^2$ 正则选样 | per-token，且**需要训练** | 筛选 | 不构成"训练前"威胁 |
| **CROPI** | 本轮 arXiv 元数据检索**未命中**任何同名工作（`ti:"CROPI"` 返回空） | — | — | **信息缺口**：需确认 CROPI 的确切标题/出处 |

**方向一核查结论**：
- **所有找到的"训练前难度/可学性"分数都是 per-token 归一化的**（IFD 是 per-token 比值；2611.38437 用 perplexity 与 per-token loss variance；LARK 用训练损失下降率）。**没有找到任何用序列级（未按长度归一化）量做"是否内化"的门控**——这与前轮结论一致，本轮用 IFD 的公式做了正面确认。
- **"训练前预测"这个动作本身已被两篇 2026 年工作完整做过**（`2611.38437` 记忆预测、`2605.30070` OPSD 预测律），且都做了留出验证与规模阶梯。**这是本 idea 最大的定位风险之一。**

---

### 1.2 方向二：记忆/背诵特定序列的 scaling law

#### (A) `2402.12170` — *Where is the answer? Investigating Positional Bias in Language Model Knowledge Extraction*（2024-02-16，v3）【已核实全文】

**这是本 idea 最危险的机制级先例。它给我们的核心现象起过名字（"perplexity curse"），并且已经发表了我们三条"经验律"中的两条。**

- **"perplexity curse"**（术语引自 Jiang et al. 2022 *Instruction-tuned language models are better knowledge learners*）："despite minimizing document perplexity during fine-tuning, LLMs struggle to extract information through a prompt sentence."
- **核心数字（Table 1，Wiki2023+，AR 模型，按答案句位置的 EM / F1）**：
  - 位置 1：**40.9 / 54.0**；位置 2：6.3 / 20.5；位置 3：8.1 / 29.8；位置 4：11.7 / 35.7；位置 5：11.6 / 37.8；位置 6：10.7 / 36.4；**平均 14.9 / 35.7**。
  - 对照：Shuffle 平均 51.6/65.7（位置 1 为 14.7/43.2）；Attn Drop 58.6/71.1。
- **最关键的一句（§4.3 末）**："the perplexities measured on $D^k$ of Wiki2023+ are **almost 1.00** for all models, which indicates that the AR model memorizes the sentences almost perfectly given previous tokens."
  → **即：teacher-forced per-token NLL ≈ 0（困惑度 ≈ 1.00），而抽取 EM 从 40.9 掉到 6.3。** 这就是我们"per-token NLL 0.967→0.701 但 $P(\text{emit})$ 仍 1e-8~0"的 2024 年已发表版本。
- **"多训没用"（Fig. 5c）**：训练迭代翻倍，"For the AR model, increasing the training iterations improves the performance in the first position, but the improvement is limited in others" → 原文标题句 **"Longer training does not solve 'perplexity curse'"**。
- **规模（Fig. 4）**：Llama-2 7B/13B/70B 都仍有位置偏置；"larger AR models demonstrate better performance in all positions, yet they still significantly degrade the performance in the middle and end"；**D-AR 13B 在所有位置超过 AR 70B**；D-AR 70B 的位置效应 <2%；Zephyr-7B 退化约 5%。
- **机制（§4.2 的假设）**：A→B→C，AR 训练让 C 只在"固定的 A、B"之后可抽取；测试时 A、B 的表达变了就抽不出。"the model seems to learn the spurious correlation between tokens to prompt the next token, which hinders memorizing information in an extractable manner."
- **补救**：D-AR（随机替换 $R\%$ 输入 token，标签保持原样）、句序打乱、attention dropout。**都是数据/正则侧，不是 loss 加权侧。**

**它没有做的（= 我们的空间）**：
1. **它的失败机制是 prefix 依赖**：模型学会依赖**训练文档里的前文句子**，而 query prompt 不提供这些前文。**我们的场景里训练与推理的 prefix 完全相同**（同一环境状态），失败机制是**概率连乘**（$\log P=\sum_t\log p_t$，240 token 的动作即使 per-token NLL 0.7 也有 $\ell\approx170$ nats）。**这个区分必须用实验证明，而不是靠论证。**
2. 它测的是**短答案事实抽取 EM**，不是**长动作的整体发射概率**。
3. 没有序列级发射概率、没有长度维度、没有门控、没有"训练前可测"。

#### (B) `2612.00901` — *Lost After the First Sentence: How Fine-Tuning Stores Facts*（2026-12-01）【已核实全文】

**这是"给对前缀就能发出、给错入口就发不出"最干净的外部证据**，与我们的"首 token argmax 从不翻转"是同一族现象的两种表现。

- **核心数字**：
  - demasking（当前 SOTA）下，Wiki 文档**首句**事实召回 **97%**，**后句**只有 **53%**（Qwen3-4B，Fig. 1c；四个模型、两个 benchmark 都出现）。
  - 训练时每篇文档**打乱一次**并固定：被移到开头的 27%→**58%**；被移出首句的 95%→**60%**。
  - **"The later facts are not lost: shown the sentences before them, even shuffled, the model recalls 96% of them."**（Wiki 文本续写：给前文句子（即使打乱）后 96%，只给它自己句子的开头 60%。）
  - 原文另一处：续写训练文本到某一处，demasking 产出该处内容 **98%**；而开篇句能恢复下一句的事实（**99%**），却很少恢复五句之后的事实（**4%**）。
  - 反向问题同理失败；demasking 的反向 Biography 准确率在所有模型上为 **0**。
- **Anywhere（他们的解法）**：每 epoch 换句序 + 一半样本整句 mask + 一部分样本只给 subject + 回放 base 自己的数学解。3B–8B 四个模型、16 个问题方向中 **15 个超过 demasking（14 个显著）**，平均 **85.0 vs 74.1**；GSM8K / IFEval 最多低 4 点。7B/8B 无文档上下文回答 90–92% 反向 Biography；3B/4B 配 LLM 改写 94–96%（demasking 57–75%）。
- **一个与我们高度相关的细节**：仅回放**句子起点 token（约占答案 7%）**就把 GSM8K 从 38 恢复到 **82**，"because at sentence starts the fine-tuned model reaches for the biography's 'He' and 'She'"。→ **入口 token 是可干预的，且干预入口 token 的代价很小。** 这对我们的贡献 4（分叉点加权）是正面的可行性证据。

**判断**：`2612.00901` + `2402.12170` 合起来已经把"**位置/入口决定能否发出，而 per-token 似然不反映它**"做成了一条完整的 2024→2026 研究线。**我们的论文必须把这条线写进相关工作并明确区分机制**，否则会被当成它的 agent 版本。

#### (C) 记忆标度律本身

| 工作 | 对象 | 关键数字 | 与我们的关系 |
|---|---|---|---|
| **`2611.01564`** *Meta-memorization and memorization scaling laws in transformers*（2026-11-01）【仅摘要】 | 随机二进制序列 | 容量（bits）随参数近似线性；**更大的模型记忆更快（需要更少重复）**；记忆速率 $r(t)\sim t^\beta$，指数固定、**上界随规模上升**；meta-memorization 效应使单层 transformer 也能 few-shot 记住 100-bit 序列 | **最接近"要多少训练才能记住一个特定序列"的标度律**，但对象是随机比特串、指标是"记忆速率 vs 训练时间"。它已经指出"更大模型更快"→ 我们的贡献 3 的**预期方向**已被指出 |
| **`2406.15720`** *Scaling Laws for Fact Memorization of LLMs*（Lu et al. 2024）【仅摘要】 | 事实知识 | 容量与模型规模**线性**、与训练 epoch **负指数**；记住整个 Wikidata 需要 1000B 非嵌入参数 × 100 epoch；偏好高频与困难事实；后学事实覆盖先学事实 | **"要多少 epoch"最直接的标度律**。它预测"记住一个具体东西需要很多 epoch"，与我们"8 遍不够"一致。必须引 |
| **`2309.14316` / `2309.14402` / `2404.05405`** Physics of LM 3.1/3.2/3.3【仅摘要】 | 知识存储/操作/容量 | 3.3 给出知识容量标度律（约 2 bits/param 量级）；3.1 知识存储与抽取分离；3.2 知识操作（reversal curse） | Allen-Zhu & Li 的知识抽取结论（**必须打乱/增广训练数据才能抽取**）与 `2402.12170` 的 D-AR 补救是同一结论的两种形式 |
| **`2604.04943`** *The Illusion of Latent Generalization: Bi-directionality and the Reversal Curse*【仅摘要】；**`2602.02470`** *Breaking the Reversal Curse via Identity Bridge*【仅摘要】；**`2510.09885`** *Demasking Fine-Tuning for Knowledge Injection*【仅摘要】 | reversal curse | — | 同一研究线的 2025–2026 后续 |
| **`2611.06062`** *Adapting Qwen3 to Tajik from 0.6B to 8B: Lower Text Loss Did Not Mean Better Understanding*（2026-11-04）【仅摘要】 | Qwen3 0.6B–8B + LoRA | 文本损失在每个规模上都降了 **0.60–1.45 nats/token**，但**没有一个**改善阅读理解；Belebele 上 1.7B/8B 不变、4B 掉 3.7 点、0.6B 涨 4.2 点但接近随机；8B 继续预训练 375M token 后 Belebele +9.9 点 | **独立的"per-token loss 降了但能力不动"证据，且用的就是 nats/token 口径与 Qwen3 阶梯**。同时它给了"训练能消掉多少 nats/token"的外部量级：0.60–1.45 |
| **`2604.08519`** *Cram Less to Fit More*【仅摘要】 | 事实记忆的信息论形式化 | 训练数据信息量超过模型容量时事实准确率次优；频率分布偏斜时更糟；仅用**训练损失**做数据选择可把 GPT2-Small 的事实记忆提高 1.3×，相当于 10× 大的模型 | "用 loss 选数据能提高记忆效率"，与我们的门控相邻但方向是"提高记忆" |

**方向二核查结论**：**没有找到任何工作测过"让模型在给定状态下发出一个特定长序列需要多少训练"并给出标度律**（以 nats / epoch 为自变量）。最接近的三个是：`2611.01564`（随机比特串的记忆速率 vs 训练时间）、`2406.15720`（事实容量 vs 模型规模与 epoch）、`2611.38437`（自然文本记忆率 vs 模型规模）。**但"per-token 似然降到接近 0 仍发不出"这个现象本身已被 `2402.12170` 发表**，这是本轮最重要的负面发现。

---

### 1.3 方向三：首 token / 分叉点

- **"teacher-forcing 下 argmax 首次失配位置在训练后的变化"**：**没有找到任何工作报告这个量**。最接近的是：
  - `2402.12170` / `2612.00901`：位置依赖的抽取失败（见上），但它们报的是**按答案句位置分组的 EM**，不是"argmax 首次失配位置在训练前后的变化"。
  - `2609.16617` *Divergence Timing and Cumulative Disagreement under KV-Cache Eviction*（2026-09-15）【仅摘要】：给出**首次失配（first-divergence timing）**的精确分解——"the expected mismatch fraction equals a first-mismatch contribution plus post-divergence exposure multiplied by its mismatch rate"；288 篇文档上失配后暴露占四个聚合失配 gap 的 **85–90%**；SnapKV 50% 保留比 SnapKV-512 / recent-token 保留更晚进入分叉。→ **"首次失配位置"作为一个被正式定义的量已有先例**（虽然场景是 KV-cache 驱逐，不是训练）。我们的 `first_mismatch` 应当用它的语言定义，这会让指标更规范；但也说明这个量不是我们发明的。
- **"divergence-point weighting / token 级 loss 重加权用于改变 argmax"**：**没有找到以"分叉点"为权重位置的工作**，但找到**三种现成的、可以直接借用的 argmax 干预机制**：

| 工作 | 机制 | 关键数字 | 对贡献 4 的意义 |
|---|---|---|---|
| **`2611.19135`** *How Much Determinism Can Fine-Tuning Buy? Margin Regularisation Against Batch-Induced Token Flips*（2026-11-14）【仅摘要】 | 对 **top-1 / top-2 logit gap** 做 hinge 惩罚，缩放到实测噪声分位数的 2 倍 | GSM8K 上 token flips **−35%**、divergence 从 **53.8%→38.1%**，代价 **1.3–2.9** 准确率点（随 margin 单调增加）；**surviving flips 的 logit gap 中位数 0.125 在所有 arm 都不变**；扰动幅度依赖可表示精度（bf16 vs fp16 **8.00×**，fp16 vs fp32 **8192×**）；在 6 个模型上否定了 7 个假设，包括"per-model viability diagnosis" | **存在性证明：训练确实能改变 argmax**，且给出了直接可用的损失形式。**它也是我们最强的对照**：用 margin hinge 能不能翻我们的首 token？它的"gap 中位数 0.125 不变"提醒我们：软惩罚改不动大 gap——而我们要翻的 gap 是"整个 240-token 动作"的量级 |
| **`2610.19685`** *Beyond Distribution Matching: Selective Margin Preservation for SFT*（SRP-SFT，2026-10-14）【仅摘要】 | 原文第一句："SFT changes logit margins among non-target tokens **at teacher-forced prefixes**"。在固定 teacher-forced prefix 上对**参考模型 top-K 非目标 token** 的 margin 下界做 hinge（达到即停） | Qwen3-4B-Base + UltraFeedback，一 epoch：MATH-500 pass@1 **49.56%→54.56%**、四指标代码均值 **65.91%→69.50%**（相对 LP-SFT，seed 1234）；三个 seed 都超过 CE 与 LP-SFT | **最接近的机制**（teacher-forced prefix 上的 margin hinge），但方向相反：它**保持**非目标 margin，我们想**抬高**目标 token 的 margin。可作为贡献 4 的实现骨架 |
| **`2611.04632`** *Self-Privileged Fine-Tuning*（SPFT，2026-11-03）【仅摘要】 | token 级权重；理论刻画：动态加权（DFT）诱导**尖锐化**分布，静态加权诱导的目标分布 $\propto$ 数据分布 × 冻结先验；SPFT 用"冻结的初始模型 + 特权信息"作先验给 token 权重，贝叶斯分解显示它按"每个目标 token 对预测 ground-truth 结果的信息量"重加权 | 数学推理与代码生成上超过标准 SFT 与其他基线 | **"用特权信息教师做 token 加权"的现成机制**，形式与我们的贡献 4 最接近，但权重来自**信息量**而非**分叉位置** |
| **`2611.16736`** *On the Difficulty of Sequence-Level Supervised Learning for Autoregressive Language Models*（2026-11-12，v2）【已核实全文】 | 理论 | 贪心解码与自回归采样对应的两种序列级损失**都无下界**；用自回归 Gumbel trick 证明"采样损失 = Gumbel 扰动下贪心损失的期望"；对采样过程 stop-gradient 得到的 moment-matching 方向**不是任何损失函数的梯度**，但**证明它是 AR NLL 在函数空间的有效下降方向**；方差高。结论："**teacher forcing may well be 'all you need'**" | **贡献 4 的理论天花板**：直接优化序列级发射是有病态的（无下界），所以 per-token 代理（分叉点加权）是唯一合理路线。同时它给了我们一个引用来解释"为什么 SFT 的 per-token 目标不保证发射" |
| **`2607.16240`** *Normalized Rewards for Preference Optimization*（2026-06-26）【仅摘要】 | 维持 chosen/rejected 的**总长度归一化概率**作正则 | 发现 DAA 的似然变化**集中在少数 outlier（低似然）token** 上；Llama-3.1-8B-Instruct 上 AlpacaEval2 相对 **+20%**、通用 benchmark 相对 **+9%**；正则"mitigates displacement within preferred responses overall, and for the outlier tokens specifically, by utilizing low-likelihood tokens" | **"似然位移集中在少数低似然 token"的独立证据**。与我们的观察互补：文献说位移集中在低似然 token，我们说**连低似然 token（首 token）的 argmax 都没翻** |
| **`2410.08847`** *Unintentional Unalignment*（likelihood displacement）【本地笔记，前轮已引】 | — | — | 同一现象的早期版本 |

**方向三核查结论**：
- **"多遍 SFT 后 teacher-forcing argmax 首次失配位置从未前移"这个具体现象：无人报告**。这是我们最不容易被抢的实证（前轮已判定，本轮在扩充检索后仍成立）。
- **但"改变 argmax"的机制已有三种现成方案**（margin hinge、teacher-forced margin 保持、特权先验 token 加权）。**贡献 4 若只做"divergence-point weighting"会显得单薄，建议直接做成三种机制的对照检验。**
- **一个必须提前想清楚的风险**：`2612.00901` 报告"仅干预句子起点 token（约 7%）就把 GSM8K 从 38 恢复到 82"——如果分叉点加权**能**翻转首 token，那我们的壁垒主张就要从"不可能"退到"代价高"。**贡献 4 的两种结果都要有预案。**

---

### 1.4 方向四：序列级 vs per-token 归一化

前轮已覆盖（不再重核）：`2610.10478`（BPB，$\rho=0.964$；§2 原文 "Raw likelihood is strongly affected by sequence length, confounding comparisons unless scores are length-normalized"，引 Holtzman et al. 2021 + Magnusson et al. 2024）、`2610.19834` WebKD（Def.1 premium 是**每 token**；Assumption 3 独立发射；Theorem 2 部署发射概率 = 片段连乘；Corollary 2 per-token premium budget）、`2607.23364`（不可能性定理）、`2612.28456`（pooled loss −14.05pp）、HiLL Eq.6 / HAD Eq.4–6 / OG-OPD（明写 "keeping the original token normalization unchanged"）/ `2612.31820`（per-token JSD）。

**本轮新增**：

| 工作 | 与归一化的关系 | 关键数字/原句 | 判断 |
|---|---|---|---|
| **`2607.00152`** *GRPO, Dr. GRPO, and DAPO Are Three Operations on One Number*（2026-06-30）【仅摘要】 | 证明三者只调一个数（组标准差） | "What looks like a harmless normalization step is the dial that decides where learning happens and how strongly." | **"归一化不是免费的"在 RL 侧的 2026 版表述**。可用于支撑"归一化选择有后果"，但它的"归一化"是优势归一化，不是长度归一化 |
| **`2610.37719`** *What a Weight Update Buys: Leverage Across Training Stages*（2026-10-27）【仅摘要】 | leverage = Fisher 二次型 / 同规模随机方向 | 预训练窗口在 prose 上与随机方向无差别；SFT 是随机的 **5×**；RL-Zero/RLVR **400–1500**；DPO **400–23000**；bf16 无 fp32 master 冻结 36–99% 坐标、leverage 降最多 7 倍；**"leaving one component out traces the level to the length-normalized loss and its batch size of 128 together"** | 最后一个数字直接说明**长度归一化的 loss 是可复现性的关键组件**。同时 leverage 是我们贡献 3（规模依赖）可借用的测量仪器 |
| **`2405.14734`** SimPO【仅摘要】 | 用**长度归一化的平均 log prob** 作 reference-free reward（与 DPO 的求和相反） | — | **"同一个量在偏好学习里两种归一化都有支持者"的最早高影响例子**。这本身就是"归一化选择是设计选择"的证据 |
| **`2611.16736`**【已核实全文】 | 序列级损失无下界 | 见 §1.3 | 理论侧支撑"序列级量用于**测量**是良定义的，用于**优化**是病态的" |
| **`2611.06476`** *The Alignment Tax Is Graded: Task-Selective Capability Loss Under Length-Normalized DPO with SFT Retention*（2026-11-04）【仅摘要，未取全文】 | 长度归一化 DPO | — | **信息缺口**：需回原文看它对长度归一化的具体主张 |
| **`2612.10386`** *Position-Aware Machine-Generated Text Detection via Contrastive Likelihood Trajectories*（2026-12-07）【仅摘要，未取全文】 | 似然轨迹的位置感知 | — | 可能与"似然的形状而非总量"相关，值得一查 |

**"归一化的选择取决于所问的问题"这个论点有没有人说过？**
- **没有找到有人这样明确表述。** 最接近的两条都只说了一半：
  - `2610.10478` §2 把"必须长度归一化"写成**正面方法学原则**（理由是跨 checkpoint / 跨 tokenizer 可比），并用 BPB 拿到 $\rho=0.964$；
  - SimPO 与 Dr. GRPO 在偏好/RL 目标上采取**相反**的归一化，各自都有实证支持——这**隐含**"归一化选择是设计选择"，但没人把它表述成"取决于所问的问题（比较 vs 发射）"。
- **判断**：这个论点本身仍然是我们的，且是本 idea 最干净的新意点（前轮已判定）。**但必须写成"归一化的选择取决于所问的问题"，并主动承认 `2610.10478` 的 $\rho=0.964$ 与 SimPO 的成功。** 任何"per-token 是错的"这种写法都会被这两篇同时反驳。

---

### 1.5 方向五：我们的"发射壁垒"是否就是 WebKD 的 perplexity premium 或 CoT-Proxy 的"保留教师文本有害"的重新表述？

**明确判断：不是重述，但有实质重叠，且必须主动区分。** 逐条给依据。

#### (A) 与 WebKD `2610.19834` 的关系【前轮全文】

**重叠（必须承认）**：
1. **数学形式已经在它附录里**。附录 E.3 的 **Assumption 3（Independent emission）**："At deployment the student writes segment $s$ into its own rationale independently with probability $q_s$"；**Theorem 2**："the deployment probability of the corrected action is $\prod_s q_s$"。→ 我们的 $P(\text{emit})=e^{-\ell}$ 就是这个连乘的 nats 形式。
2. **它也认为 per-token premium 与序列级发射不是一回事**：Def. 1 把 premium 定义为**每 token** 的超额 surprisal（"each unit of log-perplexity is a nat of average per-token surprise"），Corollary 2 的 premium budget 也是 per-token 的。
3. **它的 Fig. 2 就是我们最直观的反例**：per-token log-PPL（学生视角）总体——学生自己的文本 $\approx1.13$、教师原始改写 $\approx1.90$、WebKD 语料 $\approx1.25$；按组件（教师原始改写）——think $2.91$、plan $1.83$、memory $1.66$、**action $1.05$**。→ **action token 的 per-token 困惑度（1.05）低于学生自己文本的均值（1.13），但序列级 $\kappa_{\text{total}}$ 可达 809 nats。**

**区分依据（可写进论文，五条）**：
1. **用途不同**：WebKD 用 $\Delta_s$（片段对 $\log P(a^\star)$ 的 leave-one-out 贡献）**排序**并映射到权重 $[\phi,1]$（$\phi=0.1$，死区 0.05 nats）；我们用 $(\ell,L)$ 做**门控**（要不要内化）。
2. **它不做门控**：$\Delta_s<0$ 的片段（Remark 3 称 42%【本地笔记，本轮未重核】）**照训不误**，只是排到最低权重；我们主张"ℓ 太大就别内化，改外化"。
3. **它的量纲里没有长度**：premium 定义与预算都是 per-token 的，没有长度维度。
4. **它从未测量任何真实动作的序列级发射概率**——连乘是**假设**（独立发射），我们是**实测**。
5. **它没有"ℓ 小 → 学生本来就会"这一侧**，也没有内化/外化分流。

**推荐写法**：把 WebKD 写成**最近的先例**而不是对照组——"WebKD 在加性 twin + 独立发射假设下把部署发射概率写成片段连乘（Thm 2），并据此对片段**排序**；我们直接**测量**真实动作的序列级发射概率并用它做**门控**；WebKD 的 premium 定义与 Cor. 2 的预算都是 per-token 的。"

#### (B) 与 CoT-Proxy `2611.33148` 的关系【前轮全文】

**重叠**：
1. **配方同构**：AppWorld + Qwen3-4B，LoRA r16/α32，**8 passes**，15% 域外 KL replay——我们的"8 遍 action-only SFT"与它的 action-only 视图是同一设定（**注意：它的 lr 是 3e-5，我们是 1e-4，高 3.3 倍**）。
2. **结论同向**：它的"保留教师 CoT 文本有害"与我们的"发不出来"都指向"别硬灌教师文本"。
3. **关键数字**：AppWorld test-normal TGC——初始 $7.3\pm1.9$、action-only $17.9\pm1.6$、full-CoT $29.2\pm3.3$、**CoT-proxy $34.5\pm3.7$**；域内 replay 让 action-only 掉回 $7.3\%$（= 初始）；闭源教师（GPT-5.6 Luna）action-only $7.3\to35.1$、CoT-proxy $\to48.2$。

**区分依据**：
1. **机制不同**：CoT-Proxy 的机制是**监督内容裁剪**（think 块留空）+ **域外 KL 锚**，**不做任何按似然的筛选**。我们的机制是**似然门控**。
2. **问题不同**：它问"哪种监督格式最好"，我们问"给定一个动作，训练前能否判断它能不能被内化"。

**但 CoT-Proxy 同时是我们最大的"剂量"反驳，必须诚实处理**：
> 同一 AppWorld + Qwen3-4B + 8 passes 的配方能把 TGC 从 7.3 拉到 **34.5**（full-CoT 29.2、action-only 17.9）。审稿人会直接问：**"你的 action-only 8 遍 SFT 发不出动作，是不是因为你的配方（lr 1e-4、action-only 视图、17 个状态）不对？"**
> **必须补的对照**：在 CoT-Proxy 的完整配方（lr 3e-5、full-CoT、域外 KL replay）下重跑同一批 17 个状态，报 first_mismatch 与 $P(\text{emit})$。如果 full-CoT 下首 token 也不翻，壁垒主张大幅加强；如果翻了，壁垒主张必须限定在 action-only 视图。**这是本 idea 最关键的一个 0-GPU 之外最便宜的实验。**

---

## 2. 最接近的 5 篇（按威胁度排序）

| # | id / 日期 | 标题 | 关键数字（本轮核实） | 威胁 |
|---|---|---|---|---|
| 1 | **`2402.12170`**（2024-02-16，v3）【已核实全文】 | Where is the answer? Investigating Positional Bias in Language Model Knowledge Extraction | **文档 PPL ≈ 1.00**（per-token NLL ≈ 0）但按答案句位置 EM：位置1 **40.9/54.0**、位置2–6 **6.3/20.5、8.1/29.8、11.7/35.7、11.6/37.8、10.7/36.4**、平均 14.9/35.7；**"Longer training does not solve perplexity curse"**（迭代翻倍只改善首位）；Llama-2 7B/13B/70B 都有位置偏置，**D-AR 13B 在所有位置超过 AR 70B**，D-AR 70B 位置效应 <2%；Zephyr-7B 退化约 5% | **最高**：我们的核心现象（per-token NLL 降了但发不出；多训没用；换大模型仍有）的已发表版本 |
| 2 | **`2611.38437`**（2026-11-28）【已核实全文】 | Predicting Memorization Before Fine-Tuning Language Models | base 模型 6 维特征（zlib entropy / perplexity / per-token loss variance / 梯度范数 / one-step 绝对+相对 loss 变化），**序列长度固定 128**；Pythia-1.4B 5-fold CV AUC **0.900–0.999**（记忆率 0.015%–4.59%）；跨模型 AUC 0.924 vs 域内 0.964；**Qwen-2.5 0.5B–14B 记忆率 $\propto N^{0.39/0.43/0.83}$**（幂律 $R^2=0.89/0.90/0.997$ vs log-linear 0.76/0.82/0.83；10× 规模 → 2.5×/2.7×/6.8×）；precision@1% 幂律 $R^2\ge0.97$；蒸馏设定（7B→1.5B）AUC 0.984、记忆率 3.70% vs 3.72%；"low starting loss" = per-token loss < 0.1 | **最高**：贡献 2、3 的直接先例 |
| 3 | **`2612.00901`**（2026-12-01）【已核实全文】 | Lost After the First Sentence: How Fine-Tuning Stores Facts | demasking 下 Wiki 首句事实召回 **97%**、后句 **53%**；打乱一次：移到开头 27%→**58%**、移出首句 95%→**60%**；**给前文句子（即使打乱）召回 96%**；续写训练文本到该处 98%；开篇句恢复下一句事实 99%、五句后 4%；demasking 反向 Biography 在所有模型上为 **0**；Anywhere 在 16 个方向中 15 个超过 demasking（14 显著），平均 **85.0 vs 74.1**；3B/4B 配改写反向 94–96%（demasking 57–75%）；**仅回放句子起点 token（约 7%）把 GSM8K 从 38 恢复到 82** | **高**：入口/位置决定能否发出；且给了"干预入口 token 代价很小"的正面证据（对贡献 4 是双刃剑） |
| 4 | **`2605.30070`**（2026-05-28）【已核实全文】 | A Predictive Law for On-Policy Self-Distillation From World Feedback | 初始 student–self-teacher **准确率 gap** 线性预测最终 $\Delta$mean@4：Qwen3-8B 斜率 1.492、$R^2=0.949$、Pearson 0.974；Olmo-3-7B 斜率 0.663、$R^2=0.996$；**LOO-CV $R^2=0.949$/RMSE 0.016 与 $R^2=0.996$/RMSE 0.003**；**Qwen3 0.6B/1.7B/4B/8B 规模不变**（斜率 1.508、$R^2=0.977$）；6 种特权上下文落在同一条线；OPSD 目标是 per-token reverse KL | **高**：贡献 2 的"动作"先例（训练前预测 + 留出验证 + 规模阶梯） |
| 5 | **`2611.19700`**（2026-11-15）【仅摘要】 | Where Should LLM Agents Adapt at Test Time? In Context, in Weights, or Both | Qwen3.5-9B，109 个任务（SWE-bench Verified / **AppWorld** / ScienceWorld / BIRD-Critic-SQLite），14 种适应机制，5 种任务顺序：ICL 单独把平均成功率 **28.8%→49.4%**；ICL+GRPO 最高 **51.6%**；SDPO 效果混杂 | **中高**：贡献 5 的问题表述先例（内化 vs 外化），但**没有训练前判据** |

**次接近（务必进相关工作）**：`2611.01564`（记忆标度律 + 更大模型记忆更快）、`2406.15720`（事实记忆 vs 规模线性 / vs epoch 负指数）、`2611.19135`（margin hinge 能翻 argmax：flips −35%、divergence 53.8%→38.1%、代价 1.3–2.9 点、surviving gap 中位数 0.125）、`2610.19685`（teacher-forced prefix 上的 margin hinge：MATH-500 49.56%→54.56%）、`2611.16736`（序列级损失无下界；"teacher forcing may well be all you need"）、`2611.06062`（0.60–1.45 nats/token 下降但能力不变，Qwen3 0.6B–8B）、`2609.17848`（Qwen3 0.6B–32B：LoRA-SFT 在 18 个设定中 15 个最强；LoRA > 全参）、`2611.26361`（弱模型的记忆容量上限：199 条 → 51.2%，~29 条 → 55.4%）、`2608.22339`（BASM：AppWorld 外部化 +23.8%）、`2612.21547`（BubbleTune：AppWorld 27.2%→33.4%）、`2308.12032`（IFD = per-token 比值，结构性盲于发射）。

---

## 3. 逐条判定

| # | 我们的主张 | 判定 | 依据 |
|---|---|---|---|
| 1a | "$P(\text{emit})=e^{-\ell}$" 是经验律 | **不成立（是定义）** | $\ell\equiv-\log\pi_{\theta_0}(a^\star)$ 时 $P(\text{emit})=\pi(a^\star)=e^{-\ell}$ 是恒等式。**写成"经验律"会被审稿人第一轮打回。** 经验内容必须改成：① $\ell$ 训练前可测且稳定；② 训练只能消掉有界的 nats；③ 首 token argmax 从不翻转；④ 因此存在由 $(\ell,L)$ 决定的可训练窗口 |
| 1b | per-token 散度不能预测发射（per-token NLL 0.967→0.701 但 $P(\text{emit})$ 仍 1e-8~0） | **已被做过（作为现象）** | `2402.12170`：文档 PPL≈1.00 而抽取 EM 40.9→6.3。**我们只能主张"在 agent 修复动作 + 相同 prefix 的设定下复现并量化"** |
| 1c | 多遍 SFT 不解决 | **已被做过** | `2402.12170` Fig.5c "Longer training does not solve perplexity curse"；`2406.15720` 的 epoch 负指数律 |
| 1d | 首 token argmax 在 8 遍 SFT 后从不翻转（17/17） | **新颖（无人报告）** | 扩充检索后仍未找到。但需用 `2609.16617` 的 first-divergence 语言规范定义，并排除"贪心 vs 采样"的口径质疑 |
| 1e | 壁垒随 $L$ 增长 | **增量偏弱** | 前轮已判：数学上平凡（$\log P=\sum$）；`2606.10385` AR-OPD 已实测长度依赖的支持集缺口；`2602.01523` 的 $\xi=H/\mathbb{E}[T]$ 已是长度比。**新意只能来自实测，且 $n=17$ 的统计必须补** |
| 2 | 训练前诊断 $(\ell,L)$ + 留出验证 | **增量（动作已被做过）** | `2611.38437`（base 特征 + 一次微调标签 → 预测未来运行，跨域/跨模型/跨规模迁移）；`2605.30070`（LOO-CV $R^2=0.949/0.996$）。**我们的新意：预测量换成指定动作的序列级 NLL；目标从连续增益换成硬壁垒；用途从审计/排序换成门控** |
| 3 | 规模依赖（4B vs 8B/14B） | **增量，且预期方向已被指出** | `2611.38437` $N^{0.39\sim0.83}$；`2611.01564` 更大模型记忆更快；`2402.12170` 7B/13B/70B；`2611.06062` 0.6B–8B。**只能主张"在 agent 修复动作上、以 nats 口径实测壁垒本身的移动量"** |
| 4 | 分叉点加权能否翻转首 token | **新颖（作为检验）**；机制有三种现成方案 | `2611.19135` / `2610.19685` / `2611.04632`；`2611.16736` 给出理论上限；`2612.00901` 的"仅干预句子起点 token 就恢复 38→82"是双刃剑 |
| 5 | 路由：该内化还是该外化由 $(\ell,L)$ 判定 | **问题已被占，判据未被占** | `2611.19700` 已实测 ICL vs GRPO vs SDPO（AppWorld）；`2612.21547` / `2608.22339` 给出两侧的正面结果；`2611.26361` 给出外化侧容量上限 |
| — | **序列级（未归一化）散度作为门控量** | **新颖（本轮再次确认）** | 所有找到的门控/加权量都是 per-token：HiLL Eq.6、HAD Eq.4–6、OG-OPD（明写保留原 token 归一化）、`2612.31820` 的 JSD；数据选择侧的 IFD 是 **per-token 比值**（把答案固有难度除掉）；`2611.38437` 用 perplexity + per-token loss variance 且**固定长度 128**。**这是三条里最值得主打的。** |

---

## 4. 投 ICML 的最大风险与 framing 修改

### 4.1 最大风险（按严重度）

**风险 1（最高）：被当成 "perplexity curse / positional bias" 的 agent 版本。**
`2402.12170`（2024）+ `2612.00901`（2026-12）已经发表："per-token 似然降到接近 1.00，但模型从 query prompt 发不出内容"，并且已经给了"多训没用"和"换 70B 仍有"两个结论。审稿人最可能写：**"本文把 perplexity curse 从知识注入搬到 agent 修复动作上，变量换成了序列级 NLL 与长度，机制相同。"**

**风险 2（高）：被当成 "训练前预测" 的第三次重复。**
`2611.38437` 已经做了"训练前、用 base 特征、预测具体序列会不会被学会"（AUC 0.900–0.999，Qwen 0.5B–14B 标度律）；`2605.30070` 已经做了"训练前预测最终增益 + LOO 验证 + 规模不变"。审稿人会写：**"训练前预测微调结果已有两篇，本文换了预测量。"**

**风险 3（中高）：被当成 "内化 vs 外化" 的判据补充。**
`2611.19700` 已在 AppWorld 上实测 ICL vs GRPO vs SDPO；`2612.21547` / `2608.22339` 已给出两侧的正面结果。

**风险 4（中）：配方质疑。**
CoT-Proxy 用同一 AppWorld + Qwen3-4B + 8 passes 把 TGC 从 7.3 拉到 34.5。审稿人会问："你的 action-only + lr 1e-4 是不是配方不对？"

**风险 5（中）：内部数字不一致。** 见 §6.1。

### 4.2 建议的 framing（把不可抢的东西放最前，把已被占的东西降级）

**核心 claim 建议改为**：

> **内化是一个发射问题，而发射概率的量纲是 nats × 长度。**
> 把一个纠正动作 $a^\star$ 内化进小模型能否成功，取决于学生能否把它**整体发出**，即 $P(\text{emit }a^\star)=\exp(-\ell)$，$\ell=-\log\pi_{\theta_0}(a^\star)$，训练前一次前向即可测得。现有工作用于门控/加权/数据选择的量全部**按长度归一化**：HiLL Eq.6 的 $\hat\rho_c$、HAD Eq.4–6 的 $\Delta_t$、OG-OPD 的 token gap、OPSD 初始化的 JSD、以及数据选择侧的 IFD（$\text{IFD}=s(A)/s(A|Q)$，两个 $s$ 都是按词数平均的交叉熵，**比值把答案固有难度与长度都约掉了**）。这个归一化是为**跨 checkpoint / 跨候选答案比较**引入的（`2610.10478` §2 明确写出：raw likelihood is strongly affected by sequence length, confounding comparisons unless length-normalized；它用 BPB 拿到 $\rho=0.964$），被误用到了**发射**问题上。**归一化的选择取决于所问的问题。**
> 我们不声称这是新现象：知识注入侧的 perplexity curse（`2402.12170`）与入口位置依赖（`2612.00901`）已经表明 per-token 似然不反映"能否发出"。本文的贡献是三件事：
> 1. **机制不同**：perplexity curse 的失败来自 **prefix 依赖**（模型学会依赖训练文档的前文，而 query prompt 不提供）；我们的设定里训练与推理的 **prefix 完全相同**，失败来自**概率连乘**（$\log P=\sum_t\log p_t$）。我们在 17 个 AppWorld 修复状态上实测：8 遍、lr 1e-4 的 action-only SFT 后 per-token NLL 从 0.967 降到 0.701，而 **17/17 个状态的首 token argmax 一次都没翻**（`first_mismatch` 训练前后都是 0）。
> 2. **量纲不同**：序列级发射概率与 per-token 散度可以给出相反的排序。WebKD Fig.2 的直接反例：教师改写的 action token 的 per-token log-perplexity 是 **1.05**，低于学生自己文本的 **1.13**——per-token 尺度上最"不外来"的部分，正是序列级尺度上最不可能被整体发出的部分（我们实测 500-token 级动作的 $\ell$ 可达 809 nats）。
> 3. **用途不同**：WebKD 在"独立发射 + 加性 twin"假设下把部署发射概率写成片段连乘（Thm 2）并据此**排序**；我们直接**测量**真实动作的序列级发射概率并用它做**门控**（内化 vs 外化）。`2611.38437` 已经证明"训练前预测哪些序列会被学会"可行（base 特征 AUC 0.900–0.999），但它用 per-token 困惑度、**把序列长度固定为 128 token**、用途是隐私审计；`2605.30070` 已经证明"训练前预测最终增益"可行，但其预测量是**任务级准确率差**、目标是**连续增益**。本文把预测量换成**指定动作的序列级 NLL**，把目标换成**能否内化的硬上界**。

**必须做的 framing 降级（写进论文的"我们不声称"清单）**：
1. 不写"我们发现 per-token 归一化是错的"→ 写"**对发射这个问题**是错的量纲；对排序这个问题是对的（`2610.10478` 用 BPB 拿到 $\rho=0.964$；SimPO 用长度归一化 reward 成功）"。
2. 不写"$P(\text{emit})=e^{-\ell}$ 是经验律"→ 写"**可训练窗口**：在固定剂量下，$\ell$ 的可消减量有上界，且上界随 $L$ 下降"。
3. 不写"我们第一次做到训练前预测"→ 明确引用 `2611.38437` 与 `2605.30070`，写成"把记忆预测（per-token、固定长度、审计用途）与 gap 预测律（任务级、连续增益、规模不变）统一到一个可解释的两参门控判据"。
4. 不写"我们提出内化/外化分工"→ 引用 `2611.19700`，写成"给已有分工一个训练前可测的判据"。
5. 不写"壁垒随长度线性增长"→ 写"发射概率随长度单调下降，长度是比 per-token 散度更强的预测因子"，并补齐统计。
6. 不把 WebKD 写成"没考虑序列级"→ 写成**最近的先例**（Thm 2 已写出连乘，用途是排序）。
7. 不写"perplexity curse 无关"→ 写成"同一现象的另一种机制"，并用 prefix 一致性的对照实验来证明机制不同。

---

## 5. 贡献 1–5：最安全的表述与必须补的实验

### 贡献 1：经验律 / 可训练窗口

**最安全的表述**：
> 在固定的训练剂量下（Qwen3-4B + LoRA、8 遍、lr 1e-4、action-only 视图），AppWorld 的 17 个经环境验证的修复动作（长度 40–553 token，中位 240；$\ell$ 分布 0.2–809.5 nats）呈现三个可复算的事实：(i) 训练前一次前向即可测得 $\ell$，且 $\ell$ 与 $L$ 一起决定了 $P(\text{emit }a^\star)=e^{-\ell}$ 距发射阈值的差距；(ii) 8 遍 SFT 把 per-token NLL 从 0.967 降到 0.701，但 **17/17 个状态在 teacher-forcing 下的 argmax 首次失配位置从未前移**（训练前后都是 0），且训练与推理的 prefix 完全相同，因此这不是 exposure bias / prefix 依赖；(iii) $\ell\le25$ nats 的 4 个状态 θ0 成功率已达 31.2%，内化收益上限约 +2.5pp，低于跨运行噪声（SD 1.6pp）。**我们不声称 $P(\text{emit})=e^{-\ell}$ 是经验律**（它是 $\ell$ 的定义）；我们声称的是：可被内化的动作集合在 $\ell$ 上有明确上界，且这个上界随 $L$ 下降。已有的 perplexity curse（`2402.12170`：文档 PPL≈1.00 而抽取 EM 40.9→6.3；"longer training does not solve"）与入口位置依赖（`2612.00901`：首句 97% vs 后句 53%，给对前文 96%）表明 per-token 似然不反映"能否发出"；本文的机制不同（概率连乘而非 prefix 依赖），并第一次在 agent 修复动作上以 nats 口径量化它。

**必须补的实验（按性价比排序）**：
1. **【最关键】CoT-Proxy 配方对照**：用 `2611.33148` 的完整配方（lr 3e-5、full-CoT 视图、15% 域外 KL replay、LoRA r16/α32）在同一批 17 个状态上重跑，报 `first_mismatch` 与 $P(\text{emit})$。**若 full-CoT 下首 token 也不翻 → 壁垒主张大幅加强；若翻了 → 必须把主张限定在 action-only 视图。** 这直接回应风险 4。
2. **剂量扫描**：1/2/4/8/16/32 遍 × lr {3e-5, 1e-4, 3e-4}，给出 $\ell_{\text{after}}$ vs $\ell_{\text{before}}$ 的曲线与饱和点。这把"8 遍不够"变成"可消减量有上界"，也是对 `2402.12170` Fig.5c 的定量升级。
3. **prefix 一致性的机制对照（区分 perplexity curse）**：把 $a^\star$ 的前 $k\in\{1,2,4,8,16\}$ 个 token 拼进 context，再看首 token argmax 是否翻转。**若翻 → 说明是入口/prefix 问题（与 `2612.00901` 同机制）；若不翻 → 说明是概率连乘问题（我们的机制）。** 这是本轮最重要的可救实验。
4. **采样口径**：$T\in\{0.6,1.0\}$ 下首 token 与前 $k$ token 的采样命中率。CoT-Proxy / HinT-SD / WebKD 的评测都用采样（$T=0.6$ 等），只报 greedy argmax 会被质疑"采样就行"。
5. **per-state 逐状态表**：$(\ell_{\text{before}}, \ell_{\text{after}}, L, \text{per-token NLL before/after}, P(\text{emit})\text{ before/after}, \text{first\_mismatch before/after})$，不要用区间倍数（见 §6.1）。
6. **统计**：$\ell$ 对 $L$ 的回归（斜率 = 平均 per-token NLL，$R^2$）；$\log P$ 对 $L$ 与对 $\log L$ 的拟合比较（"线性 vs 幂律"口径必须分清）；$n=17$ 的 bootstrap CI 或置换检验；控制 per-token NLL 后长度的偏效应。

### 贡献 2：训练前诊断

**最安全的表述**：
> 训练前预测微调结果已有两条路线：`2611.38437` 用 base 模型的 6 维特征（zlib entropy、perplexity、per-token loss variance、梯度范数、one-step 绝对/相对 loss 变化）预测"哪些序列会被逐字记住"（Pythia-1.4B 5-fold CV AUC 0.900–0.999；跨模型 0.924 vs 域内 0.964；Qwen-2.5 0.5B–14B 记忆率 $\propto N^{0.39\sim0.83}$），但它用 per-token 困惑度、**把序列长度固定为 128 token**、用途是隐私审计；`2605.30070` 用初始师生**准确率差**线性预测最终增益（Qwen3-8B $R^2=0.949$、Olmo-3-7B $R^2=0.996$、LOO-CV RMSE 0.016/0.003、Qwen3 0.6B–8B 规模不变），但预测量是任务级结果、目标是连续增益。本文把两者统一到一个**两参、可解释、可作门控**的判据 $(\ell,L)$：预测量是**指定动作的序列级 NLL**，目标是**能否内化的硬上界**，并在留出的修复状态上验证。

**必须补的实验**：
1. **留出状态验证**：LOO 与分层 CV，报 AUC、校准曲线与决策阈值。**注意 `2611.38437` 与 `2605.30070` 都已做过 LOO/CV，所以"我们做了留出验证"本身不是新意，新意在预测量与目标。**
2. **【关键】与 `2611.38437` 的 6 维特征同口径对比**：在我们 17 个状态上算 zlib entropy、perplexity、per-token loss variance、梯度范数、one-step 绝对/相对 loss 变化，与 $(\ell,L)$ 比 AUC / 校准。**如果他们的 6 维特征在我们数据上更好，我们的 $(\ell,L)$ 就没有优势——这个对比必须做，否则审稿人会直接要求。**
3. **门控的决策效用**：按 $(\ell,L)$ 分流 vs 随机分流 vs 全内化 vs 全外化 的任务分对比，**配对、avg@k≥3**（ASSAY 实测 AppWorld 同 harness 重跑翻转 21.5–28.8%，44.2% 的失败轨迹落在"另一次运行就能过"的任务上）。
4. **明确区分"ℓ 训练前可测"与"ℓ 训练后可测"**：后者是平凡的，前者才是贡献。
5. **报告 $(\ell,L)$ 之外的候选特征**（如 one-step relative loss change——`2611.38437` 发现它是最强单特征之一），不要假装两参就够了。

### 贡献 3：规模依赖

**最安全的表述**：
> 壁垒如何随模型规模移动，是把负结果变成规律的关键。已有工作给出了预期方向：`2611.38437` 测得微调记忆率随模型规模幂律上升（$N^{0.39}\sim N^{0.83}$，10× 规模 → 2.5×–6.8× 记忆率）；`2611.01564` 测得更大的 transformer **记忆更快**（需要更少重复）、记忆速率 $r(t)\sim t^\beta$ 的上界随规模上升；`2402.12170` 测得 Llama-2 7B/13B/70B 都仍有位置偏置、D-AR 13B 在所有位置超过 AR 70B；`2611.06062` 测得 Qwen3 0.6B–8B 上文本损失降 0.60–1.45 nats/token 而阅读理解不变。本文在 Qwen3 4B/8B/14B 上实测**壁垒本身**（以 nats 计的可训练窗口与 $\ell$ 分布）的移动量，并检验"per-token NLL 随规模下降"是否足以抵消长度带来的连乘。

**必须补的实验**：
1. 同一批 17 个状态在 4B/8B/14B 上重算 $\ell$ 与 $L$（只需前向，最便宜）。**必须报 $\ell$ 的完整分布而非只报中位数**——因为关键问题是"per-token NLL 的下降是否抵消长度"。
2. **【决定性】8B/14B 上做一次 8 遍 SFT，验证 `first_mismatch` 是否仍为 0。** 若 14B 上翻转了，壁垒主张必须限定在 4B；若仍为 0，这是把负结果变成规律的最强证据。
3. 报告 $\ell$ 随规模的变化是"整体平移"还是"尾部收缩"（8/17 个状态在 292–810 nats 的那一段在 14B 上是否消失）。
4. 借用 `2610.37719` 的 leverage（Fisher 二次型比）作为"训练把权重推多远"的补充测量，说明 8 遍 SFT 的 leverage 是否与规模无关。
5. 明确说明我们的规模阶梯（4B/8B/14B）与已有阶梯（`2611.38437` 0.5B–14B、`2611.06062` 0.6B–8B、`2609.17848` 0.6B–32B）的覆盖关系，避免被说"规模阶梯已有三篇"。

### 贡献 4：建设性检验

**最安全的表述**：
> 我们检验三种能改变 argmax 的机制能否突破壁垒：(i) **divergence-point weighting**（对分叉点附近的 token 加权）；(ii) **top-1/top-2 logit gap 的 margin/hinge 正则**（`2611.19135` 用它在 GSM8K 上把 token flips 降 35%、divergence 从 53.8% 降到 38.1%，代价 1.3–2.9 准确率点，且 surviving flips 的 logit gap 中位数 0.125 不变）；(iii) **特权先验 token 加权**（`2611.04632` 的 SPFT）。我们不声称提出新方法；我们把"能否翻转首 token"作为一个**判决性检验**：能 → 得到一个方法并报告代价；不能 → 加强壁垒主张。直接优化序列级发射不是可行路线：`2611.16736` 证明贪心/采样对应的序列级损失**无下界**，stop-gradient 得到的 moment-matching 方向不是任何损失函数的梯度。

**必须补的实验**：
1. 三种机制在同一批状态、同一剂量下对比，报 `first_mismatch` 翻转率与 $P(\text{emit})$。
2. **报"翻转首 token 所需的 top-1/top-2 logit gap"实测值**，与 `2611.19135` 的 0.125 对照。
3. 若能翻转，**必须报代价**（准确率点损失、per-token NLL 变化），因为 `2611.19135` 用 1.3–2.9 点换 35% flip 减少。
4. **两种结果都要有预案**：`2612.00901` 报告"仅回放句子起点 token（约 7%）就把 GSM8K 从 38 恢复到 82"——**入口 token 的干预代价可能很小**，所以"能翻转"是完全可能的。若能翻转，论文必须从"壁垒不可能"退到"壁垒的代价"，并把贡献 1 改成"可训练窗口"而非"硬壁垒"。

### 贡献 5：路由含义

**最安全的表述**：
> 内化与外化的分工已被提出并实测：`2611.19700` 在 AppWorld 等四个环境上用 Qwen3.5-9B 比较 ICL / GRPO / SDPO（ICL 把平均成功率 28.8%→49.4%，ICL+GRPO 51.6%，SDPO 效果混杂）；`2612.21547` 的 BubbleTune 在 Qwen3-32B 上把经验内化进 LoRA（AppWorld 27.2%→33.4%）；`2608.22339` 的 BASM 在 AppWorld 上靠外部化 +23.8%。本文的贡献是给这个已有分工一个**训练前可测的判据**：$(\ell,L)$ 高的动作应外化，$(\ell,L)$ 低的动作内化收益本就低于噪声。**注意外化侧也有容量上限**：`2611.26361` 报告弱模型（gpt-oss-120b，基线 39.9%）用全部 199 条 guideline 只到 51.2%，用约 29 条子集反而到 55.4%；而强模型（DeepSeek-V3.2）用全部 191 条持续提升（任务 +9.5 点、场景 +16.1 点）。

**必须补的实验**：
1. 分流对照（按 $(\ell,L)$ 分流 vs 随机 vs 全内化 vs 全外化），配对、avg@k≥3。
2. **必须报外化侧的容量限制**（按我们的 4B 学生，外化能承载多少条修复动作），否则"外化"会被当成免费午餐。`2611.26361` 的"弱模型从子集获益更多"是必须引的外部锚点。
3. 报内化与外化的**成本对比**（`2612.21547` 指出文本化经验会让 prompt 增长 17K–60K token、p99 TTFT 涨至多 10×）。

---

## 6. 信息缺口

### 6.1 我们自己数据的内部一致性（最紧急）

1. **【新发现，必须修】"训练能消掉的绝对量约 3–25 nats"与"per-token NLL 0.967→0.701"矛盾。**
   按给定的数：per-token NLL 下降 0.266 nats/token；动作长 40–553 token ⇒ 绝对消减量约 **10.6–147 nats**，不是 3–25。若"3–25 nats"指的是 $\ell_{\text{after}}$ 的绝对下降量，则对应的 per-token 下降是 $3/L\sim25/L$（L=240 时为 0.0125–0.104 nats/token），与 0.266 差 2.5–20 倍。**必须核对这两个数是否来自不同的记录集或不同的测量口径**（例如"3–25 nats"是否只统计了 $\ell\le25$ 的那 4 个状态）。这是标题级数字，不能带着矛盾进论文。
2. **【新发现，必须修】"$P(\text{emit})$ 仍 1e-8~0"混了两类状态。**
   若某状态 $\ell_{\text{before}}\ge292$、消减量约 64 nats（0.266×240），则 $\ell_{\text{after}}\approx228$，$P(\text{emit})\approx10^{-99}$，**远低于 1e-8**。1e-8 对应 $\ell_{\text{after}}\approx18.4$ nats，只可能来自 $\ell$ 很小的那几个状态。**必须按状态拆开报**：$\ell\in[292,810]$ 的 8 个状态是 $P(\text{emit})\lesssim10^{-99}$，不是 1e-8。
3. **"1.6×–323×"现在可以自洽**（前轮 `novelty_synthesis` 已复核无误）：它对应逐状态的 per-token NLL 从 0.0178（145 token 状态）到 0.940（553 token 状态），而 0.701 是全体平均。**建议改用逐状态三列表** $(\ell_{\text{after}}, L, \ell_{\text{after}}/\ln 5)$，不要用区间倍数，避免再被算术质疑。
4. **$\ell$ 的中位数口径**：前轮已指出 `raw_training_recipes.md`（2026-12-20）写"中位 142 nats"，而 `novelty_synthesis` 复算为 **101.5 nats**（17 状态）。本轮给的是"$\ell$ 分布 0.2–809.5、8/17 在 292–810"——若 8/17 ≥292，中位数落在 292 以上，与 101.5 和 142 都矛盾。**这三个数必须统一。**（若 8/17 ≥292，则中位数 ≥292；请核对"8/17"的计数是否正确。）
5. **"首 token argmax 一次都没翻"必须同时给采样口径**（见贡献 1 实验 4）。
6. **"ℓ 小 → 学生本来就会"的因果链缺一环**：只有 θ0 成功率 31.2%（4 个状态），缺"内化后的实际增益"（配对、同一批任务）。$n=4$ 的功效必须正面说明。
7. **剂量口径**：我们是 lr 1e-4、8 遍；CoT-Proxy 是 lr 3e-5、8 遍、LoRA r16/α32 + 15% 域外 KL replay。**配方差异必须在方法节写清。**

### 6.2 文献侧要回原文的数字

1. **`2611.38437`**：Table 10（Qwen-2.5-1.5B / Llama-3.2-1B 的 5-fold CV AUC）、Table 23（每个规模 × 数据集的 CV AUC）、Table 8 的指数 95% CI 具体值、Table 9（recall@1% / precision@1% 的指数）、Figure 2/9 的特征分布（memorized vs non-memorized 的 perplexity 与 one-step relative loss drop 的具体分位数）。**特别是"memorized 序列的 perplexity 分布"——这直接关系到我们"ℓ 小 → 学生本来就会"这一侧的外部锚点。**
2. **`2402.12170`**：Fig. 3 的 bioS 曲线（生日句位置 1→5 的 EM 具体值）、Fig. 5(a) 的困惑度随位置的具体数值、Table 1 中 D-AR 的完整六行、Table A（不同模型规模的位置 EM）。**这些数字是我们"机制区分"论证的直接对手，必须精确。**
3. **`2612.00901`**：Table 1 的八个设定（4 模型 × 2 benchmark 的首句/后句准确率）、Table A4 的 Wilson 区间、Table A5（generation-free ranking 96%/94% vs demasking 25%/32%）、Table A13（GSM8K 83→38）。
4. **`2611.19135`**：六个模型家族 × 三种精度的扰动分位数具体值、hinge 的 margin 缩放系数、35% flip 减少对应的准确率损失区间。
5. **`2610.19685`**：SRP-SFT 的 hinge 形式与 top-K 的 K 值、"finite-step condition for reducing aggregate violations"的具体条件、六个额外 backbone 的结果。**这是贡献 4 的实现骨架，必须读全文。**
6. **`2611.04632`**（SPFT）：先验权重的具体形式与 $\beta$ 类超参、SPFT 相对 SFT/DFT 的具体增益数字。
7. **`2611.16736`**：moment-matching 方向的方差量级、它在什么条件下是有效下降方向（定理的具体条件）。
8. **`2611.06476`**（Alignment Tax Is Graded）与 **`2612.10386`**（Position-Aware MGT Detection）：本轮只取到摘要，需回原文看它们对"长度归一化"与"似然形状 vs 总量"的具体主张。**这两篇可能已经在说"归一化的选择取决于所问的问题"，必须排除。**
9. **WebKD `2610.19834`**：Fig.5 的 $\beta$ 最优值（已知主表 $\beta=0.03$，扫描 $\{0,0.03,0.3,3\}$）；"42% 片段 $\Delta_s<0$"与 Remark 3 关于 masking 的预测是否被验证（本轮未重核）。
10. **CROPI**：arXiv 元数据检索未命中同名工作。**需确认它的确切标题/出处**（可能是 2025 年之前或非 arXiv）。
11. **`2611.01564`**：$r(t)\sim t^\beta$ 的 $\beta$ 具体值、容量线性律的斜率（bits/param）、meta-memorization 的 few-shot 记忆 100-bit 的具体条件。**这是"要多少训练才能记住一个序列"最接近的标度律，数字必须精确。**
12. **`2611.19700`**：AppWorld 上的分环境数字（只有四个环境的平均 28.8%→49.4%/51.6%）、SDPO "mixed effects" 的具体方向。
13. **未覆盖的检索面**：本轮无全文检索引擎（OpenAlex/Semantic Scholar 均 429）。**建议补做**：① 抓 `2402.12170` / `2612.00901` / `2611.38437` 的 LaTeX 源码（含 bib 与表格数字）；② 用它们的参考文献做反向滚雪球（尤其 `2402.12170` 引的 Jiang et al. 2022 与 Pan et al. 2025 这条线）；③ 若能拿到 Semantic Scholar / OpenAlex API key，做一次全文级检索验证"无人用序列级散度做门控"。

---

## 附：本轮核实到的关键数字一览（可直接引用）

| 论文 | 数字 | 标注 |
|---|---|---|
| `2611.38437` | Pythia-1.4B 5-fold CV AUC（All）：FineWeb 0.997、PG-19 0.999、OpenWebMath 0.983、The Stack 0.944、WildChat 0.900、Enron 0.985；记忆率 0.015%/0.053%/0.31%/2.56%/4.09%/4.59%；seed SD ≤0.003 | 【已核实全文，Table 1】 |
| `2611.38437` | 跨模型 AUC 0.924 vs 域内 0.964；loss 特征 0.924/0.942、梯度 0.907/0.946、文本 0.69–0.72 | 【已核实全文，Table 7】 |
| `2611.38437` | 记忆率 $\propto N^{0.83}$（FineWeb）/$N^{0.43}$（The Stack）/$N^{0.39}$（WildChat）；幂律 $R^2=0.89/0.90/0.997$ vs log-linear $0.76/0.82/0.83$；10× 规模 → 6.8×/2.7×/2.5×；precision@1% 幂律 $R^2\ge0.97$；recall@1% $R^2$ 0.56–0.83 | 【已核实全文，Table 8/9】 |
| `2611.38437` | 蒸馏（Qwen2.5-7B→1.5B，The Stack）：记忆率 3.70% vs 直接微调 3.72%；AUC 0.984（全）/0.976（梯度）；recall@10% 90.7% vs 86.0%；近似记忆（BLEU≥0.75）AUC 0.960/0.931 | 【已核实全文，附录 A.4/A.5】 |
| `2611.38437` | 特征定义：perplexity、$\text{Var}_t[\ell_t]$、梯度范数、one-step 绝对/相对 loss 变化（$\eta=2\times10^{-5}$）；**序列长度固定 128 token**；"low starting loss" = per-token loss < 0.1；记忆定义 = 50-token prefix + 贪心 50-token 精确匹配 | 【已核实全文，§3/§5】 |
| `2605.30070` | Qwen3-8B：截距 −0.003、斜率 1.492、$R^2=0.949$、Pearson 0.974（$p=0.001$）；Olmo-3-7B：斜率 0.663、$R^2=0.996$、Pearson 0.998；LOO-CV $R^2=0.949$/RMSE 0.016 与 $R^2=0.996$/RMSE 0.003；Qwen3 0.6B–8B 斜率 1.508、$R^2=0.977$、Spearman 1.0 | 【已核实全文】 |
| `2402.12170` | Wiki2023+ AR 按答案位置 EM/F1：40.9/54.0、6.3/20.5、8.1/29.8、11.7/35.7、11.6/37.8、10.7/36.4、平均 14.9/35.7；Shuffle 平均 51.6/65.7；Attn Drop 58.6/71.1 | 【已核实全文，Table 1】 |
| `2402.12170` | **"the perplexities measured on $D^k$ of Wiki2023+ are almost 1.00 for all models"**；"Longer training does not solve 'perplexity curse'"；Llama-2 7B/13B/70B 均有位置偏置，D-AR 13B 全位置超过 AR 70B，D-AR 70B 位置效应 <2%；Zephyr-7B 退化约 5% | 【已核实全文】 |
| `2612.00901` | 首句 97% vs 后句 53%；打乱一次：27%→58%、95%→60%；给前文（打乱）96%、只给自身句首 60%；续写至该处 98%；开篇句恢复下一句 99%、五句后 4%；demasking 反向 Biography 全模型为 0；Anywhere 16 方向中 15 胜（14 显著），平均 85.0 vs 74.1；3B/4B 配改写反向 94–96%（demasking 57–75%）；仅回放句子起点 token（约 7%）把 GSM8K 38→82 | 【已核实全文】 |
| `2611.16736` | 贪心/采样两种序列级损失**无下界**；采样损失 = Gumbel 扰动下贪心损失的期望；moment-matching 方向不是任何损失函数的梯度但是 AR NLL 的有效下降方向；方差高；"teacher forcing may well be 'all you need'" | 【已核实全文】 |
| `2308.12032` | $\text{IFD}=s_\theta(A)/s_\theta(A|Q)$，两个 $s$ 都是**按答案词数 $N$ 平均的交叉熵**；阈值 1 过滤错配；10% 数据；"Typically the Conditioned Answer Score is always smaller than the Direct Answer Score" | 【已核实全文】 |
| `2611.01564` | 容量（bits）随参数近似线性；更大模型记忆更快；$r(t)\sim t^\beta$（指数固定、上界随规模上升）；单层 transformer few-shot 记住 100-bit 序列 | 【仅摘要】 |
| `2406.15720` | 事实容量 vs 模型规模线性、vs 训练 epoch 负指数；记住整个 Wikidata 需 1000B 非嵌入参数 × 100 epoch；偏好高频与困难事实；后学覆盖先学 | 【仅摘要】 |
| `2611.06062` | Qwen3 0.6B–8B + LoRA：文本损失降 0.60–1.45 nats/token，阅读理解无一改善；Belebele 1.7B/8B 不变、4B −3.7、0.6B +4.2（近随机）；8B 继续预训练 375M token 后 +9.9 点 | 【仅摘要】 |
| `2611.19135` | top-1/top-2 gap hinge：GSM8K token flips −35%、divergence 53.8%→38.1%、代价 1.3–2.9 点；surviving flips 的 gap 中位数 0.125 不变；扰动 bf16 vs fp16 8.00×、fp16 vs fp32 8192× | 【仅摘要】 |
| `2610.19685` | SRP-SFT（teacher-forced prefix 上对参考 top-K 非目标 margin 做 hinge）：Qwen3-4B-Base + UltraFeedback，MATH-500 pass@1 49.56%→54.56%、四指标代码均值 65.91%→69.50%（seed 1234，相对 LP-SFT） | 【仅摘要】 |
| `2611.04632` | SPFT：静态加权目标 $\propto$ 数据分布 × 冻结先验；动态加权（DFT）诱导尖锐化分布；用"冻结初始模型 + 特权信息"作先验给 token 权重 | 【仅摘要】 |
| `2607.16240` | DAA 似然变化集中在少数 outlier（低似然）token；Llama-3.1-8B-Instruct AlpacaEval2 相对 +20%、通用 benchmark 相对 +9% | 【仅摘要】 |
| `2610.37719` | leverage：预训练窗口 ≈ 随机方向；SFT 5×；RL-Zero/RLVR 400–1500；DPO 400–23000；bf16 无 fp32 master 冻结 36–99% 坐标、leverage 降至多 7×；水平可追溯到"length-normalized loss 与 batch size 128" | 【仅摘要】 |
| `2607.00152` | GRPO / Dr. GRPO / DAPO = 组标准差的三种操作；"What looks like a harmless normalization step is the dial that decides where learning happens and how strongly." | 【仅摘要】 |
| `2611.19700` | Qwen3.5-9B，109 任务四环境，14 种机制：ICL 28.8%→49.4%；ICL+GRPO 51.6%；SDPO 效果混杂 | 【仅摘要】 |
| `2612.21547` | BubbleTune（Qwen3-32B，4×H200）：AppWorld 27.2%→33.4%、WebArena-Shopping 16.3%→21.8%，恢复 ACE/ReasoningBank 增益的 78%/81%；文本化经验使 prompt 增 17K–60K token、p99 TTFT 涨至多 10× | 【仅摘要】 |
| `2608.22339` | BASM：AppWorld 任务成功率至多 +23.8%、BFCL 准确率 +5.0%、AgentDojo 攻击成功率 −4.6%、AppWorld 平均步数 −6.6%；procedure skills 把错误工具的 margin 抬高 47% | 【仅摘要】 |
| `2611.26361` | AppWorld：DeepSeek-V3.2 用全部 191 条 guideline 任务 +9.5 点、场景 +16.1 点；gpt-oss-120b 基线 39.9% → 全部 199 条 51.2% → 约 29 条子集 55.4% | 【仅摘要】 |
| `2609.17848` | Qwen3 0.6B–32B 六模型：LoRA-SFT 在 18 个设定中 15 个最强（in-distribution）；跨数据集 GRPO 赢 29/54 但平均优势 <1 点；LoRA > 全参微调（更好保留预训练 agentic 行为） | 【仅摘要】 |
| `2609.16617` | 首次失配分解：期望失配比例 = 首次失配贡献 + 失配后暴露 × 失配率；288 篇文档上失配后暴露占四个聚合 gap 的 85–90% | 【仅摘要】 |
| `2611.38437` / `2605.30070` / `2611.01564` / `2406.15720` 等 | 见上 | — |
