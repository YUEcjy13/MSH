# raw_novelty_2_feasible_region —— "内化可行域"新颖性与差异化调研

调研日期：2026-12-23。任务：判断"内化存在由 $\ell=-\log\pi_{\theta_0}(a^\star)$ 与动作长度共同刻画、且被两头挤压的可行域；判据必须是序列级发射概率而非 per-token 归一化散度"这一组主张的新颖性。

**方法与检索覆盖（决定本报告"未找到"类结论的可信度）**
- 本机 WebSearch/WebFetch 不可用；用 `curl` 走代理查 arXiv API（`export.arxiv.org/api/query`，仅检索**元数据**：标题/摘要/作者/注释，**不检索全文**），共 10 批约 45 条 query。
- 用 `curl` 抓取 arXiv HTML 全文并核对数字，共 13 篇：2610.19834、2610.10478、2609.35319、2608.09826、2612.30546、2612.02327、2612.31820、2611.16174、2605.17873、2611.33148、2602.01523、2606.10385、2612.11322。
- 通用搜索引擎（Bing）经代理返回的 HTML 无法解析出有效结果（返回与 query 无关的页面），Semantic Scholar API 匿名 429。**因此本次没有做全文级检索**，"文献里没有人做过 X"这类判断只能覆盖到 arXiv 元数据 + 上述 13 篇全文的引用网络。
- 已读本地前期笔记避免重复：`document/reading_notes/g4_hint_privileged.md`、`g5_onpolicy_correction.md`、`g9_repair_and_distillation.md`，以及 `ducc_review/raw_training_recipes.md`（2026-12-20，已覆盖 WebKD / CoT-Proxy / JudgeMix / HinT-SD / HINT，本报告只补它没做的"可行域/量纲"这一维）。

标注：**【已核实全文】** = 本次抓到 arXiv HTML 全文并核对到原句/原数字；**【仅摘要】** = 只核到 arXiv 摘要；**【本地笔记】** = 来自项目内已有精读笔记，本次未重核；**【推断】** = 我的推理，不是论文结论。

---

## 0. 结论速览

| 我们的主张 | 判断 | 最接近的已有工作 | 风险 |
|---|---|---|---|
| **A. 内化可行域被两头挤压**（ℓ 大 → 发不出来；ℓ 小 → 学生本来就会） | **增量（框架已被占，机制与量纲未被占）**。两头挤压的"叙述"在 2026 年已被三篇独立工作以不同变量提出：2612.31820（token 级散度"既要不同又要可学"）、2602.01523（相对预算 ξ 的 deficient/balanced/ample 三区）、2612.02327（PAC 可行前沿 + "internalization trap"） | 2612.31820 / 2602.01523 / 2612.02327 | 中高：审稿人会说"两头挤压不是新洞察"。必须把新意压在**变量选择**（序列级发射概率 × 动作长度）与**用途**（内化/外化分流）上 |
| **B. 判据必须是序列级发射概率；per-token 归一化的门是错的量纲** | **新颖（作为"门控"量）**。所有找到的门控/加权量都是 per-token 归一化的（HiLL Eq.6、HAD Eq.4–6、OG-OPD、WebKD Def.1、2612.31820 的 JSD）；**没有找到任何用序列级（未归一化）散度做门控的工作**。但"per-token 归一化有代价"这一更弱的命题已被 2607.23364 证明（不可能性定理）、被 2612.28456 实测（pooled loss −14.05pp） | 2607.23364（理论）、2612.28456（实测）、2610.10478（明确写出"原始似然受长度强烈影响，必须长度归一化"这一惯例的来源） | 中：真正的威胁不是"有人做过"，而是"per-token 是学界共识惯例，且 2610.10478 用 BPB 拿到 ρ=0.964"。必须把论点限定在**发射**这个问题上 |
| **C. 发射壁垒随动作长度线性增长** | **增量偏弱，且有一个方法学漏洞**。长度依赖的"不可达/支持集缺口"已被 2606.10385（AR-OPD）实测并随长度放大；但"序列级发射概率 = per-token 概率的连乘 ⇒ 总 NLL 对长度线性"在数学上是平凡的（且与 scaling-law 里"自然文本 per-token NLL 近似与长度无关"同源），且我们报的是 $\text{corr}(\log\text{长度},\log P(\text{emit}))=-0.772$，这是**幂律**的统计量，与"线性增长"不是同一个命题 | 2606.10385（长度依赖的支持集缺口）、2602.01523（ξ=H/E[T] 的长度比）、2606.18216 ZPPO | 高：需要补回归与 CI；且 17 个样本上的 −0.772 不足以支撑"线性" |

---

## 1. 最接近的已有工作

### 1.1 WebKD —— 2610.19834《Teaching Agents in their Own Style: Blackbox Teacher Distillation for Web Agents》【已核实全文】

这是**最接近、也是最危险**的一篇，因为它已经在附录里写下了我们主张的数学雏形。

- **做了什么**：教师定位学生失败轨迹里最早的错误步，从该步起重写五段式响应（think/plan/step/memory/action），不执行；用 K=3 条学生自己写的风格范例让教师"用学生的风格写"；损失里做"动作信息量加权"（按片段对 $\log P(a^\star)$ 的 leave-one-out 贡献 $\Delta_s$ 排名映射到 $[\phi,1]$，$\phi=0.1$，死区 0.05 nats）与"角色非对称 KL 锚"（推理/计划/记忆 token 锚住，动作 token 不锚）。
- **perplexity premium（本次核对到原始数字）**：Def. 1 把 premium 定义为**每 token** 的超额 surprisal（"each unit of log-perplexity is a nat of average per-token surprise"）。Fig. 2 的 per-token log-perplexity（学生视角）**总体**：学生自己的文本 $\approx 1.13$、教师原始改写 $\approx 1.90$、WebKD 语料 $\approx 1.25$；**按组件（教师原始改写）**：think $2.91$、plan $1.83$、memory $1.66$、**action $1.05$**。
  - 对我们的直接含义【推断】：动作 token 的 per-token 困惑度（1.05）**低于学生自己文本的均值（1.13）**。也就是说"教师动作在 per-token 尺度上并不外来"。这正好是我们"per-token 门会放过 500-token、$\kappa_{\text{total}}=809$ 的动作"的**独立旁证**：per-token 看上去最正常的那一段，恰恰是序列级最不可能被整体发出的那一段。
- **关键：它已经有"序列级发射概率"**。附录 E.3 的 **Assumption 3（Independent emission）**："At deployment the student writes segment $s$ into its own rationale independently with probability $q_s$"；**Theorem 2**："the deployment probability of the corrected action is $\prod_s q_s$"（连乘），且"每吸收 1 nat premium 换来的增益在 $\Delta_s$ 上严格递增、在 $\Delta_s=0$ 为零、$\Delta_s<0$ 为负"。Remark 3 说明 42% 的片段 $\Delta_s<0$【本地笔记，本次未在 HTML 中核到该数字】，它们不被 mask，只被排到最低权重。
  - **判断**：我们"发射壁垒"的数学形式（$\prod$ per-token 发射概率 = $e^{-\kappa_{\text{total}}}$）**在 WebKD 附录里已经以"独立发射 + 加性 twin"的形式出现**。它的新意在"按 $\Delta_s$ 排序分配权重"，不在"连乘"。
  - **但它没有做的**：它**不做门控**（$\Delta_s<0$ 的片段照训不误，只是权重低）；premium 的定义与 Corollary 2 的"premium budget"都是**每 token** 的；它没有测过任何真实动作的序列级发射概率；没有长度分析；没有"ℓ 小 → 学生本来就会"这一侧。
- 其他可引用的机制：Lemma 1（梯度范数被 surprisal 夹住）、Prop. 3（premium 决定 uniform SFT 的更新在 rationale 与 action 之间怎么分）、Theorem 1（单轮重标注的 DAgger 式界，把教师定位/纠正误差与"学生与重标注过程的逐步不一致"分开）。

### 1.2 Before They Can Solve —— 2610.10478【已核实全文】

- **做了什么**：在成功轨迹的"决定性步"（累积补丁第一次通过测试的那一步）上探 base checkpoint，预测后训练后的 agent 能力。三个探针：Decisive-Action BPB、Patch MCQ、前缀条件 pass@K。
- **关键数字**：决定性步 BPB 的 Spearman $\rho=0.964$，全步平均 BPB $0.915$（SWE-bench Verified，10 个 checkpoint）。Patch MCQ 逐项独立打分（argmin-BPB）$\rho$ 只有 $0.665/0.578$，联合打分 $0.867/0.903$【本地笔记】。前缀 pass@16 $\rho=0.952$，K=32 反而降到 $0.906$【本地笔记】。屏蔽工具调用格式 token 在 SWE-Verified 语料上把 $\rho$ 从 $0.79$ 提到 $0.92$【本地笔记】。
- **对我们最重要的一句原文**（§2 相关工作，Likelihood-based evaluation）："**Raw likelihood is strongly affected by sequence length, confounding comparisons unless scores are length-normalized** (Holtzman et al., 2021). Bits per byte (BPB) is one normalization that keeps checkpoints with different tokenizers comparable (Magnusson et al., 2024). We adopt BPB."
  - **判断**：per-token/长度归一化这个惯例的**出处被这篇明确写出来了**（Holtzman et al. 2021 的 surface-form competition 传统 + Magnusson et al. 2024 的跨 tokenizer 可比性）。它的用途是**跨 checkpoint 比较**，我们的用途是**判断一个具体动作能否被发出**。这两件事对归一化的需求相反。这给我们一个非常干净的立论方式（见 §4），也说明"per-token 是错的"必须限定在发射这个问题上，否则会与一篇 ρ=0.964 的实证撞车。
- 它的 BPB 定义：$\text{BPB}=\text{NLL(bits)}/\text{动作字节数}$，只算语义内容 token，屏蔽工具调用格式 token。与我们 $\ell$ 的差别正好是那个归一化因子。

### 1.3 HinT-SD / JudgeMix / CoT-Proxy —— 都**没有**按学生似然做门控【已核实全文】

- **HinT-SD（2605.17873）**：analyzer 选 ≤3 个 failure-relevant 步 + 每步一条 <3 句纠正反馈；把反馈作为**特权上下文**，用同一策略当教师，在**学生自己采样的动作 token** 上做反向 KL。它**不写 $a^\star$**，因此天然绕开"发不出来"。AppWorld：Avg@4 $9.74\to18.46$，Best@4 $19.32\to31.11$（BFCL v3 Avg@4 $31.56\to41.88$）。选步依据是 analyzer 的"failure-relevant"判断，**不是任何似然/散度门**。
- **JudgeMix（2611.16174）**：judge（专家模型）二值判断学生动作是否合理，合理则 $\omega_t=w$、不合理则 $\omega_t=1$。**已核实**：9B 上"降低已正确步的监督权重持续提升性能"（单调），2B 上"存在甜点"（本地笔记给的具体值是 9B 峰值 $w=0$、2B 甜点 $w=0.5$，本次 HTML 未提取到具体数值）。它的门是**语义 judge 的二值判断**，不是散度；粒度是**步级**，不是 token 级。
- **CoT-Proxy（2611.33148）**：AppWorld + Qwen3-4B 的完整配方（LoRA r16/α32/全 linear、lr 3e-5、8 passes、15% 域外 KL replay）。**已核实数字**：AppWorld test-normal TGC 初始 $7.3\pm1.9$；action-only $17.9\pm1.6$；full-CoT $29.2\pm3.3$；CoT-proxy $34.5\pm3.7$；域内 replay 让 action-only 掉回 $7.3\%$（= 初始）；闭源教师（GPT-5.6 Luna）action-only $7.3\to35.1$、CoT-proxy $\to48.2$。**它不做任何按似然的筛选**；它的做法是**裁剪监督内容**（think 块留空）+ 域外 KL 锚。

### 1.4 用"序列级 vs per-token"散度做门控/加权的工作

这一节直接回答任务里点名的核查项。

| 工作 | 门控/加权的量 | 归一化方式 | 与我们的关系 |
|---|---|---|---|
| **HiLL** 2604.00698 | hint reliance $\rho(\tau;q,h)=\log\pi_\theta(\tau|q+h)-\log\pi_\theta(\tau|q)$，实际估计量 $\hat\rho_c=\frac{1}{|C|}\sum\rho(\tau)/|\tau|$（Eq.6） | **按长度归一（per-token）** | 【本地笔记 g4】这是最直接的"用 per-token 散度给提示打分"的先例；我们的门原本也是 per-token KL 阈值 0.5 |
| **HAD** 2610.02858 | $\Delta_t=\frac{1}{|\tilde a|}\log\pi_\theta(\tilde a^\phi|\tilde x,z^\theta)-\frac{1}{|a|}\log\pi_\theta(a^\phi|\tilde x,z^\theta)$（Eq.4–6），配 $\ell_{\text{pref}}=-\log\sigma(\beta\Delta_t)$ | **per-token** | 【本地笔记 g9】同样是长度归一化的动作级对比 |
| **OG-OPD** 2609.35319《Teacher-Student Gaps Are Not Enough》 | 论点是"大的 token 级师生 gap 可能是良性的，小 gap 可能决定结果"，改用**配对续写的最终任务结果**校准 turn 权重 | **明确保留原 token 归一化**（"Keeping the original token normalization unchanged"；"no additional normalization by the sum of weights is introduced"） | 【已核实全文】它已经论证"局部 gap 不足以决定监督是否有益"，但替代量是**结果**，不是序列级发射概率；完全没有长度与量纲的讨论 |
| **SKALD** 2608.09826 | 退火指数倾斜目标，**下调"学生似然极低"的教师偏好 token**；另有"经验门"只在验证 rollout 显示教师优势为正时启用蒸馏 | token 级倾斜；门是结果级 | 【已核实全文】**最接近"低学生似然 → 不要硬推"的现成机制**，但它是 loss 内的软重加权，不是"要不要内化"的门 |
| **SuRe** 2608.25643《A Token-Level Analysis of Sampled-Token Reverse-KL OPD》 | 逐 token 梯度 $\ell_1$ 范数分解为"师生 log-prob 差 × 学生 softmax 因子"；SuRe 进一步放大低学生概率 token 的权重 | per-token | 【仅摘要】方向与 SKALD 相反（放大而非下调），说明"低学生概率 token 该怎么办"尚无共识 |
| **OPSD Initialization** 2612.31820《Stronger, Yet Not Better》 | 两个代理：problem-level complementarity、**token 级师生散度（JSD / reverse KL）**；LD-SFT 上调**低散度** token 权重 | per-token（在学生自己的 rollout 上算） | 【已核实全文】**最接近"两头挤压"叙述的实证工作**，见 §1.5 |
| **AR-OPD** 2606.10385《Beyond Absolute Imitation》 | Top-$k$ disagreement + **Support Gap**（教师落在学生局部可信支持集之外的概率质量）；Fig.4 教师的 pass@4 随特权上下文长度从 $90.18\%$ 掉到 $9.09\%$（768–1024 token 桶） | per-token 诊断 | 【已核实全文】**最接近"长度依赖的不可达性"**，见 §1.5 |
| **Not All Teachers Are Reachable** 2612.11322 | "可达性"= 教师输出分布是否落在学生架构可表示的流形上；指标 top-16 overlap ratio 与最终 KL | per-token 分布拟合 | 【已核实全文】同名概念、**不同定义**（表示能力 vs 具体动作的发射概率） |
| **Loss Normalization in Multi-Turn Agents** 2612.28456 | "sequence-level token pooling 会按长度比给 observation 相对 action 加权"；解耦两者的 token 平均 | 这是**归一化方式**的实证 | 【仅摘要】pooled loss 让 ScienceWorld 三 seed 成功率低 **14.05pp**；是"归一化选择会实质改变 agent 训练结果"的独立证据 |
| **不可能定理** 2607.23364 | 证明在 outcome reward + GRPO 设定下，**没有**长度加权方案能同时满足"梯度无偏"与"长度不变"；给出参数族 $f_\alpha(L)=L^{\alpha-1}$（$\alpha=0$ = GRPO，$\alpha=1$ = Dr. GRPO）；Dr. GRPO 的长度偏置会让长轨迹按长度比主导梯度 | — | 【仅摘要】**这是"per-token 归一化不是免费的"的最强理论引用**；它讨论的是 RL 目标，不是门控 |
| **LUSPO** 2602.05261 | 指出 GSPO 的长度偏置并加以校正 | — | 【仅摘要】同主题 |

**本节的核查结论**：**没有找到任何用序列级（未按长度归一化）散度或序列级发射概率做"是否内化/是否给帮助"的门控的工作**。所有找到的门控量都是 per-token 的（HiLL、HAD、OG-OPD、2612.31820），或者干脆是结果/语义判断（SKALD 的门、JudgeMix 的 judge、GHD 2608.06065 的"学生失败且教师恢复"二值门【仅摘要】）。这一"未找到"受限于 §0 的检索覆盖。

### 1.5 "可行域 / 两头挤压 / 长度依赖"的已有表述

这一节是主张 A 与 C 的主要威胁。

- **2612.31820《Stronger, Yet Not Better: Demystifying Self-Distillation Initialization》**【已核实全文】
  - 原文关键句："divergence trades off compatibility (*can the student use the signal?*) against informativeness (*is there anything left to learn?*). Early in SFT, compatibility is the bottleneck, so lower divergence helps. Once the SFT overfit, the student already matches much of the teacher, so the disagreement may carry the useful signal. **A good teacher should therefore be different enough to be informative, yet close enough to be learnable.**"
  - 实证：短 SFT（100 步）后，**更低的 JSD 预测更大的 OPSD 增益**（1.7B/4B/8B 上 JSD 与最佳增益的相关系数为负，数值在 HTML 中被剥离）；随着 SFT 进入过训练，相关性减弱甚至反转。JSD 本身随 SFT 步数非单调。
  - **这就是"两头挤压"**：一头是"太远 → 学不动"，一头是"太近 → 没东西可学"。而且第二头的原因表述（"the student already matches much of the teacher"）与我们"ℓ 小 → 学生本来就会"几乎同句。
  - **它没有做的**：量是 per-token JSD/reverse KL，在**学生自己的 rollout** 上算；对象是 **OPSD 的初始化选择**，不是"某个具体修复动作要不要内化"；没有长度维度；没有序列级发射概率；没有内化/外化分流。
- **2602.01523《A Relative-Budget Theory for RLVR in LLM Reasoning》（Wachi et al.）**【已核实全文】
  - 定义相对预算 $\xi:=H/\mathbb{E}[T]$（生成 horizon / base policy 到第一个正确解的期望 token 数），三个区：**deficient**（$\xi\to0$，信息性轨迹稀有、样本复杂度爆炸）、**balanced**（$\xi=\Theta(1)$，RL 样本效率最高）、**ample**（$\xi\to\infty$，学习稳定但**每轮边际收益递减**）。实证给出 $\xi\in[1.5,2.0]$ 的最优带。
  - 明确把 SFT/蒸馏放进框架："standard practices such as preliminary SFT or distillation can be interpreted as mechanisms that shift tasks into the balanced-to-ample regimes by reducing the effective task difficulty"；并给出 SFT 的次优性界（附录 F）。
  - **这是文献里已有的、以"长度比"为变量的两头挤压相图**（Fig.1 明确画成相变）。我们的"长度是主导因素"与它同源。
  - **它没有做的**：ξ 是**采样统计量**（要采多少 token 才撞上一个正确解），不是"给定一个教师动作，学生能否把它整体发出"；它不做内化/外化决策；它没有 per-token vs 序列级的量纲讨论。
- **2612.02327《A PAC Theory of Post-Training: Feasibility, Compounding, and Internalization》**【已核实全文】
  - 四个结果：Visibility（组均值精度 $\Theta(1/\sqrt n)$，概率低于 $\sim1/n$ 的正确模式可以被抹掉而从未被采到）、**Feasibility frontier**（直接后训练对 needle 型目标是**指数**不可行的；挂上推理预算 $c$ 后，可行当且仅当 $n\,c\,p_0$ 超过常数，$p_0$ 是 base policy 的**每次尝试成功率**）、Compounding（迭代蒸馏每轮把成功率乘以 $\sim\eta$）、**Internalization dichotomy**（能否把推理期计算编译进权重，取决于目标是否落在直接策略类的表示度内；不可内化时"依赖度随训练成功而增长"）。
  - **dynamical internalization trap**：一旦预算准确率饱和，组内奖励全等，组相对优势消失，"内化所需的信号恰好因为推理环成功而死亡"。
  - **判断**：这是我们"ℓ 小 → 收益低于噪声"一侧的**理论版本**，也是"可行域"这个词在 2026 年最正式的一次使用。它把可行域的驱动量选成 $p_0$（**序列级**的每次尝试成功率）+ $n$ + $c$，与我们把驱动量选成 $\ell$（**给定动作的序列级 NLL**）+ 长度，是同一族想法的两种实例。
  - **它没有做的**：整个理论在 parity-ICL + rollout learner 的可解析模型里，实验是 tabular policy + 小 transformer 的模拟；**没有真实 agent、没有长度、没有任何 per-token vs 序列级的量纲讨论**；它的"trap"机制是 RL 优势塌缩，我们的机制是"学生本来就会 → 边际收益低于噪声"。
- **2606.10385 AR-OPD**【已核实全文】
  - §4.1 "Target Unreachability: The Hindsight Support Gap"：Top-$k$ disagreement 与 Support Gap（教师落在学生局部可信支持集外的质量）都在 rollout 尾部抬升，并**随特权上下文长度放大**；超过 1024 token 的序列里，support gap 在最后 40% 显著上升。Fig.4：full-view 教师 pass@4 从短桶的 $90.18\%$ 掉到 768–1024 token 桶的 $9.09\%$，对 partial-view 的边际优势在长 horizon 转为负。Fig.6 右：AR-OPD 相对 Full OPD 的优势随 rollout 长度增长（512–768 token $+5.1$ 点，768–1024 token $+7.2$ 点）。
  - **判断**：这是"长度越长、目标越不可达"最直接的实测证据。它的机制是**特权信息带来的 hindsight 漂移**（教师分布跑到学生支持集外），我们的机制是**连乘本身**（$\log P=\sum$ per-token NLL）。两者可以叠加，但不同。
- **2606.18216 ZPPO《Zone of Proximal Policy Optimization: Teacher in Prompts, Not Gradients》**【仅摘要】
  - 直接搬 Vygotsky 的"最近发展区"：只在学生平均 rollout 准确率低于一半的难题上，把教师回答与学生错误回答做成匿名候选放进 **prompt**（BCQ/NCQ）；prompt replay buffer 让每个难题在"毕业"（学生平均准确率 ≥ 一半）前持续可采样。
  - **判断**：这是"可行域"最接近的**命名级**先占（ZPD），而且它的判据（学生成功率 $<1/2$）是一个**单侧**门。它没有 ℓ、没有长度、没有序列级发射概率，也没有"太容易一侧"的显式讨论（它的 buffer 会让已解决的题毕业，等价于隐式丢弃）。
- **其他"两头/甜点"类工作**（都停在**题目/prompt 级难度**，不是动作级）：
  - 2605.27765 SC-SDPO《Restoring the Sweet Spot》：GRPO 的优势归一化天然把学习集中在中等难度题上；SDPO 的 KL 优势没有难度感知；用 $[\hat p(1-\hat p)]^{1/2}$ 加权恢复甜点。Qwen3-8B $+3.2/+4.3$（mean@16/maj@16），OLMo-3-7B $+1.8/+3.0$。【仅摘要】
  - 2605.05112《Rollout Pass-Rate Control》：二值奖励信号在 50% 通过率附近最强（奖励熵、组过滤存活率、RLOO 优势能量、成功-失败对数四个判据）；Prefix Sampling 把偏斜的组推向该区。SWE-bench Verified 上 2.01×/1.55× 墙钟加速，14B 峰值 $0.274\to0.295$。【仅摘要】
  - 2602.14868《Goldilocks RL》：Selector 预测 reward 标准差，优先选"既不太易也不太难"的题；比标准 GRPO 少用至多 78% 的优化步。【仅摘要】
  - 2605.30651 LARK：learnability factor $\rho$ = 学生训练损失下降速率，配 $\chi^2$ 正则的选样策略。【仅摘要】
  - 2604.18963《Distillation Traps and Guards》：把 teacher-student gap 列为最根本的陷阱，并用 RFT 做"可蒸馏性"校准旋钮。【仅摘要】
  - 2604.08880《Revisiting the Capacity Gap in CoT Distillation》：CoT 蒸馏常常**比蒸馏前的学生更差**；但在更现实的设定下 capacity gap 并不一致占主导，教师差距很大时更强的教师仍更好。【仅摘要】
  - 2605.11458 ATESD《Adaptive Teacher Exposure》：教师看完整参考推理时"token 目标强到无法吸收"；**师生 mismatch 随教师看到的特权推理量单调增长**；把 reveal ratio 做成可学习的控制变量。Qwen3-1.7B/4B/8B 相对 OPSD $+0.95/+2.05/+2.33$。【仅摘要】这是"特权信息给太多 → 不可吸收"这一侧的独立证据，量是 token 级 mismatch。

### 1.6 内化/外化分工的 2026 工作（都不含可行域判据）

- **InScribe** 2612.30546【已核实全文】：两阶段 on-policy RL 内化 harness 与 teacher diagnosis。Stage II 只训练"Stage-I 探针在原 harness 与采样重写下都仍未解决的任务"，teacher 诊断作为**上下文**而非预测目标。9B 学生在 Terminal-Bench 2.0 上比 Stock RL 高 7.49 点、SWE-bench Verified 高 6.74 点。**它按"是否仍未解决"选任务（单侧），没有任何似然/散度/长度判据**；本次全文 grep 未发现 learnability / feasible / likelihood / per-token / sequence-level 相关讨论。
- **SkillCore** 2611.32246【仅摘要】：把真实轨迹里的 skill-loading 脚手架删掉再 SFT，做"内化通用技能"；混合少量保留 skill 调用的轨迹。Qwen3-8B 上任务完成质量相对 base 提升 54.4%。判据是"这条技能是否通用"，不是可学性。
- **HAD** 2610.02858 / **Scaffold Separations** 2610.27157 / **COVE** 2608.01234：见本地笔记 g8/g9。HAD 的"内化/读取"是评测期隐藏消融的事后观察；Scaffold Separations 给的是最坏情况表示下界，与训练前可测的 ℓ 无关。

---

## 2. 它们没有做什么（逐条回答）

**Q2.1 是否有人刻画过"内化可行域"并指出它被两头挤压？**
- **"两头挤压"这个形状被刻画过三次，但变量都不是 $(\ell,\text{长度})$**：
  - 2612.31820 用 **token 级师生散度**（"different enough to be informative, yet close enough to be learnable"），对象是 OPSD 初始化；
  - 2602.01523 用**相对预算 $\xi=H/\mathbb{E}[T]$**（deficient/balanced/ample），对象是 RLVR 样本效率；
  - 2612.02327 用 **$n\,c\,p_0$**（组大小 × 推理预算 × base 每次尝试成功率）给出可行前沿，并用"internalization trap"描述"太容易 → 内化信号消失"，对象是 rollout learner 的 PAC 理论。
- **没有找到**以"给定教师动作的序列级发射概率"为轴、并且用它做**内化/外化分流**的工作。2612.02327 的 $p_0$ 在数学上最接近（序列级成功概率），但它是"任意正确完成"的概率，不是"这个具体 $a^\star$"的概率，且整篇是 parity 玩具模型 + 模拟。
- **判断**："可行域"这个词与"两头挤压"这个形状**已被占**；我们的新意只能落在**轴的选择**（$\ell$ = 指定动作的序列级 NLL；长度）与**用途**（内化 vs 外化的分流门）上。

**Q2.2 是否有人证明 per-token 归一化的门控是错的量纲？**
- **没有找到**。最接近的三条都不构成"证明"：
  - 2607.23364 证明了**更弱但相关**的命题：在 outcome reward + GRPO 下，"梯度无偏"与"长度不变"不可兼得，长度加权族是 $f_\alpha(L)=L^{\alpha-1}$（$\alpha=0$ 即 GRPO 的 per-token 归一化，$\alpha=1$ 即 Dr. GRPO 的序列级求和），并指出 Dr. GRPO 的长度偏置会让长轨迹按长度比主导梯度。它讲的是**训练目标的梯度**，不是"能否发出动作"的判据。
  - 2612.28456 实测了**归一化方式**的后果（pooled loss 在 ScienceWorld 上 −14.05pp），但争的是 observation/action 两类 token 的平均该分开算，不是"per-token vs 序列级"。
  - 2610.10478 把"原始似然受长度强烈影响、必须长度归一化"当作**正面方法学原则**明确写出（引 Holtzman et al. 2021、Magnusson et al. 2024），并用 BPB 拿到 $\rho=0.964$。
- **判断**：这是我们最干净的新意点，但也是最容易被打的点。**必须**把论点严格限定为："对**发射**这个问题，正确的量是 $e^{-\kappa_{\text{total}}}$；per-token 归一化是为**跨 checkpoint / 跨候选答案比较**设计的（2610.10478 §2），被误用到了门控上。"同时要正面引用 2610.10478 的成功，说明归一化在**排序**问题上是对的——这反而让我们的论点更锋利（同一个量，对不同问题需要不同归一化）。
- **一个我们手里独有的、别人没有的证据**：WebKD Fig.2 的 action token per-token log-PPL = **1.05**，低于学生自己文本的 1.13。也就是说 per-token 尺度上"教师动作最不外来"，序列级尺度上"教师动作最不可能被发出"。这是量纲错误的最直观反例。

**Q2.3 是否有人测过"发射壁垒随动作长度线性增长"？**
- **没有找到"线性"这个形式的测量**，但找到两个长度依赖的邻近结果：
  - 2606.10385（AR-OPD）：Support Gap 与 Top-$k$ disagreement 随特权上下文长度与 rollout 长度上升；>1024 token 时最后 40% 显著上升；full-view 教师 pass@4 从 $90.18\%$ 掉到 $9.09\%$；方法在长 rollout 上收益更大（$+5.1$/$+7.2$ 点）。**它的长度依赖来自 hindsight 漂移，不是连乘。**
  - 2602.01523：$\xi=H/\mathbb{E}[T]$ 直接是长度比，并给出三区相图。
- **理论层面这件事是平凡的**：序列级 NLL = per-token NLL 之和；若 per-token NLL 近似与长度无关（scaling law 里自然文本的典型情形），总 NLL 对长度线性，$P(\text{emit})=e^{-cL}$。所以"线性"本身没有理论新意，**新意只能来自实测**——而我们的实测目前有一个统计口径问题（见 §5）。

---

## 3. 我们的主张：新颖 / 增量 / 已被做过

| # | 主张 | 判断 |
|---|---|---|
| 1 | 内化存在可行域，由 $(\ell,\text{长度})$ 刻画，被两头挤压 | **增量**。"可行域 + 两头挤压"的形状已被 2612.31820 / 2602.01523 / 2612.02327 各自以不同变量提出；"内化 vs 外化"的分流问题已被 HAD / InScribe / SkillCore / COVE 占掉问题表述。**新的部分是：轴选成"指定动作的序列级 NLL + 动作长度"，并用它做内化/外化的分流门。** |
| 2 | 判据必须是序列级发射概率；per-token 归一化的门是错的量纲 | **新颖（作为门控量）**。本次检索未找到任何用序列级散度/发射概率做门控的工作；现有门控量（HiLL Eq.6、HAD Eq.4–6、OG-OPD、2612.31820）全部 per-token。WebKD 附录 E.3 的 Assumption 3 + Theorem 2 已经在**数学上**写出了连乘形式的部署发射概率，但用途是**排序分配权重**，不是门控，且 premium 的定义与预算都是 per-token 的。**这是三条里最值得主打的。** |
| 3 | 发射壁垒随动作长度线性增长 | **增量偏弱 + 有方法学漏洞**。长度依赖的不可达性已被 AR-OPD 实测；"线性"在数学上平凡；我们报的统计量（$\text{corr}(\log L,\log P)=-0.772$）是幂律口径，与"线性"不是同一命题，且 $n=17$。 |
| 4 | 8 遍、lr 1e-4 的 SFT 也翻不动首个 token 的 argmax（17/17） | **新颖且很硬**。没有找到任何工作报告"多遍 SFT 后 teacher-forcing argmax 首次失配位置从未前移"这一现象。这是我们最不容易被抢的实证。 |
| 5 | 可训练窗口 $\ell\lesssim25$ nats（训练能消掉的绝对量 3–25 nats） | **新颖（数量级层面）**。没找到任何工作给出"单次 SFT 能消掉多少 nats 序列级 surprisal"的量级估计。这条如果能做成一条小曲线（$\ell$ vs 训练后 $\ell'$，跨剂量），会是一条独立的可引用结果。 |

**总判断**：这组发现**不是**"已被做过"，但**"可行域被两头挤压"这个 framing 已经不是新的**。如果按现在的表述投稿，最可能的审稿意见是"你把 2612.31820 的 compatibility/informativeness 权衡换了个变量，并加了一个长度维度"。**能立住的差异化在"量纲"这一条**，而它恰好有最干净的证据（WebKD Fig.2 的 1.05 vs 我们的 $\kappa_{\text{total}}=809$）。

---

## 4. 差异化定位建议

### 4.1 最强的表述（建议作为论文的核心 claim）

> **"要不要内化"是一个发射问题，不是一个散度问题。** 一个修复动作能否被内化，取决于学生能否把它**整体发出**，即 $P(\text{emit }a^\star)=\exp(-\kappa_{\text{total}})$；而现有工作用于门控/加权的量（HiLL 的 $\hat\rho_c$、HAD 的 $\Delta_t$、OG-OPD 的 token gap、OPSD 初始化的 JSD）全部是**按长度归一化**的。这个归一化是为**跨 checkpoint / 跨候选答案比较**引入的（Before They Can Solve §2 明确写出：raw likelihood is strongly affected by sequence length, confounding comparisons unless length-normalized），被误用到了**发射**问题上。两者的量纲不同：per-token 归一化把"长度"从判据里除掉了，而长度恰恰是发射壁垒的**乘性**来源（$\log P=\sum_t \log p_t$）。WebKD 的 Fig.2 提供了直接反例：教师改写的 action token 的 per-token log-perplexity 是 1.05，**低于**学生自己文本的 1.13——per-token 尺度上最"不外来"的部分，在序列级尺度上是最不可能被整体发出的部分。

配套的三条实证（都不依赖任何 framing）：
1. 17/17 个状态在 8 遍、lr 1e-4 的 action-only SFT 后，teacher-forcing argmax 的**首次失配位置从未前移**（仍在第 0 个 token）。
2. per-token NLL 只从 0.967 降到 0.701；$P(\text{emit})$ 仍在 $10^{-8}\sim0$。
3. $\ell\le25$ nats 的 4 个状态，θ0 成功率已经是 31.2%。

### 4.2 应该收缩的部分

1. **"内化存在可行域"这个大词要收缩**。改成可证伪的形式："**在固定剂量（8 遍、lr 1e-4、LoRA）下，可被内化的修复动作集合在 $\ell$ 上有一个上界（约 25 nats），且这个上界随动作长度下降**"。不要声称"可行域"是一个普遍规律——2612.02327 已经有更一般的 PAC 版本。
2. **"两头挤压"要收缩成"上界由发射决定，下界由收益决定"**，并明确承认 2612.31820 的 compatibility/informativeness、2602.01523 的 deficient/ample 是同一形状的先例，我们的贡献是**换了轴**（序列级 $\ell$ × 长度）并**第一次在真实 agent 修复动作上测了它**。不要写成"我们发现了两头挤压"。
3. **"发射壁垒随长度线性增长"要收缩成"发射概率随长度单调下降，且长度是主导因素"**，并且必须补齐统计（见 §5）。在补齐之前，不要用"线性"。
4. **不要把 WebKD 说成"没考虑序列级"**。它的 Assumption 3 + Theorem 2 已经把"部署时正确动作的发射概率 = 各片段独立发射概率之积"写出来了。正确的写法是："WebKD 在加性 twin + 独立发射假设下把发射概率写成片段连乘，并据此对片段**排序**；我们直接**测量**了真实动作的序列级发射概率，并用它做**门控**；WebKD 的 premium 定义与 Corollary 2 的预算都是 per-token 的。"——把它写成**最近的先例**而不是对照组，这样反而更稳。
5. **不要把 per-token 归一化说成"错的"**。说成"**对发射这个问题**是错的量纲；对排序这个问题是对的（Before They Can Solve 用 BPB 拿到 $\rho=0.964$）"。这一句同时做到两件事：承认对方的结果、并且把"归一化选择依赖于所问的问题"变成我们的论点。
6. **"内化 vs 外化"不要当作新问题**。HAD 已经占了"给定固定 harness，学生只学 harness 给不了的部分"；InScribe / SkillCore / COVE 占了"内化 scaffold"。我们的贡献只能是"**用训练前可测的序列级发射概率做分流门**"，而不是"提出内化/外化分工"。

### 4.3 建议新增的三条引用（现在缺了会很难看）

- **2612.02327**（PAC 理论：可行前沿 + internalization trap + internalization dichotomy）
- **2602.01523**（相对预算三区，Fig.1 相图；附录 F 的 SFT 次优性界）
- **2612.31820**（"different enough to be informative, yet close enough to be learnable"）

这三条必须进相关工作，且必须写成"同一形状、不同轴"，而不是"不同问题"。

---

## 5. 信息缺口（按重要性排序）

**5.1 我们自己数据的内部一致性（最紧急，会影响主张 2 与 3 的可信度）**
1. **$\ell$ 的中位数不一致**：`ducc_review/raw_training_recipes.md`（2026-12-20）写"$\ell=-\log\pi_{\theta_0}(a^\star)$ 中位 142 nats、$142/240\approx0.59$ nats/token"，而本次给的实测是"8/17 个状态的 $\ell$ 在 292–810 nats"。若 8/17 ≥ 292，中位数不可能是 142。**必须核对这两个数字是不是来自不同的记录集（33 条 vs 17 个状态）**，并在论文里统一。
2. **"1.6×–323×"的算术对不上**。按本次给的数：$P(\text{emit})\ge0.2$ 要求 $\kappa_{\text{total}}\le\ln5=1.609$ nats，即 per-token NLL $\le1.609/|a|$。对 145 token 的动作，这是 $0.0111$ nats/token；训练后 per-token NLL 是 $0.701$，差距是 **63×**，不是 1.6×。对 553 token 是 $0.00291$ nats/token，差距 **241×**，不是 323×。反过来，若"1.6×–323×"指的是 $\ell_{\text{训练后}}/1.609$，那 1.6× 对应 $\ell\approx2.6$ nats，与"per-token NLL 0.701"矛盾。**建议改用逐状态的 $(\ell_{\text{after}},\,|a|,\,\ell_{\text{after}}/1.609)$ 三列表**，不要用区间倍数。
3. **"线性增长"的统计口径**。$\text{corr}(\log L,\log P(\text{emit}))=-0.772$ 是**幂律**口径；"线性增长"对应的是 $\text{corr}(L,\log P)$。两者在 40–553 token 的跨度上可以都很高，但**不能互相替代**。需要补：① $\ell$ 对 $L$ 的回归（斜率 = 平均 per-token NLL，$R^2$）；② $\log P$ 对 $L$ 与对 $\log L$ 的拟合比较；③ $n=17$ 的 bootstrap CI 或置换检验；④ 控制 per-token NLL 后长度是否还有偏效应（偏回归）。
4. **"首个 token argmax 一次都没翻"的表述要精确**：`first_mismatch=0` 应明确为"训练后 argmax 与 $a^\star$ 的首次失配位置仍为 0"，并同时给出**采样**口径（$T=0.6/1.0$ 下 $a^\star$ 前若干 token 的采样命中率），否则审稿人会说"greedy 下 argmax 不翻只说明贪心解码发不出，用采样就行"。注意 WebKD / CoT-Proxy / HinT-SD 的评测都用采样（$T=0.6$ 等），我们必须报采样口径。
5. **"$\ell$ 小 → 学生本来就会"的因果链缺一环**：目前只有 θ0 成功率 31.2%（4 个状态）。需要给出这 4 个状态上"内化后的实际增益"（配对、同一批任务），否则"收益低于噪声"只是推断。$n=4$ 的功效必须正面说明。

**5.2 文献侧没查到的关键数字**
1. **WebKD Fig.5 的 $\beta$ 最优值**（已知主表 $\beta=0.03$，扫描 $\{0,0.03,0.3,3\}$；HTML 表格被拆散，读不出最优值）。
2. **WebKD 的"42% 片段 $\Delta_s<0$"** 与 **Remark 3 关于 masking 的预测是否被验证**（本次 HTML 未核到该数字）。
3. **JudgeMix 的 $w$ 精确扫描值**（9B 峰值 $w=0$、2B 甜点 $w=0.5$ 来自本地笔记；HTML 只核到"9B 单调、2B 有甜点"的定性表述）。
4. **Before They Can Solve 的两处数字**：屏蔽格式 token 把 $\rho$ 从 0.79 提到 0.92（图 7a）；Patch MCQ argmin-BPB $\rho=0.665/0.578$（表 2）。来自本地笔记 g9，本次未重核。
5. **2612.31820 的相关系数具体值**（JSD 与 OPSD 增益在 1.7B/4B/8B 上的相关系数在 HTML 中被剥离成空）。这条对"两头挤压"的先例强度很关键，值得单独抓 PDF 或 LaTeX 源码核对。
6. **2612.02327 的 E2 网格表**（takeoff fraction 随 $n,c$ 的表）被 HTML 截断，只读到 "16 / 64 / 0.9" 一行。
7. **2606.10385 的 Support Gap 绝对数值**（Fig.3 只给了趋势；support gap 的具体 nats 数值未提取到）。这条是"长度依赖不可达性"的直接数字，值得补。
8. **SKALD Fig.5(c) 的 per-token KL 分位数**（p99 的具体 nats 值在 HTML 中被剥离）。
9. **2608.25643（SuRe）的具体增益数字**（只有摘要）。
10. **未覆盖的检索面**：本次无全文检索引擎（见 §0），"文献里没有人做过 X"的结论只覆盖 arXiv 元数据 + 13 篇全文的引用网络。**建议补做**：① 抓 2612.02327 / 2602.01523 / 2612.31820 / 2606.10385 的 LaTeX 源码（含 bib 与表格数字）；② 用它们的参考文献做一次反向滚雪球；③ 若能拿到 Semantic Scholar API key，做一次全文级检索。

---

## 6. 三条主张各自的风险与最安全的表述

### 主张 A：内化存在可行域，被两头挤压
- **风险**：中高。"可行域 + 两头挤压"在 2026 年已被 2612.31820（token 级散度，compatibility vs informativeness）、2602.01523（$\xi$ 三区）、2612.02327（PAC 可行前沿 + internalization trap）以不同变量提出；"内化 vs 外化"的问题表述被 HAD / InScribe / SkillCore 占掉。审稿人最可能说"你换了个变量"。
- **最安全的表述**：
  > 在固定的训练剂量下（Qwen3-4B + LoRA、8 遍、lr 1e-4、action-only 视图），AppWorld 的 17 个经环境验证的修复动作里，可被内化的集合在 $\ell=-\log\pi_{\theta_0}(a^\star)$ 上有明确上界：$\ell\le25$ nats 的 4 个状态 θ0 成功率已达 31.2%（内化收益上限约 +2.5pp，低于噪声），$\ell\in[292,810]$ nats 的 8 个状态在训练后 $P(\text{emit }a^\star)$ 仍为 $10^{-8}\sim0$。**我们不声称这是普遍规律**；我们声称这是一个可复算的、机制清晰的实证边界，并把它作为"按 $\ell$ 分流内化/外化"的依据。已有的两头权衡（2612.31820 的 compatibility/informativeness、2602.01523 的 deficient/ample、2612.02327 的 feasibility frontier 与 internalization trap）用的是 token 级散度、采样预算比与 $p_0$；本文的贡献是把轴换成**指定动作的序列级发射概率**并第一次在真实 agent 修复动作上测它。

### 主张 B：判据必须是序列级发射概率，per-token 归一化是错的量纲
- **风险**：中。风险不在"有人做过"，而在"per-token 是共识惯例且有成功案例"：2610.10478 明确把"原始似然受长度强烈影响、必须归一化"写成方法学原则并用 BPB 拿到 $\rho=0.964$；WebKD 附录 E.3 已经在数学上写出连乘形式的发射概率（Assumption 3 + Theorem 2）。若把论点写成"per-token 是错的"，会被这两篇同时反驳。
- **最安全的表述**：
  > 归一化的选择取决于所问的问题。为**跨 checkpoint / 跨候选答案比较**而引入的长度归一化（Before They Can Solve §2；Holtzman et al. 2021；Magnusson et al. 2024）是正确的；把它用到"这个修复动作能否被学生整体发出"上则是量纲错误，因为发射概率是 $e^{-\kappa_{\text{total}}}$，而长度是它的**乘性**来源。现有 agentic 工作的门控量（HiLL Eq.6 的 $\hat\rho_c$、HAD Eq.4–6 的 $\Delta_t$、OG-OPD 的 token gap、OPSD 初始化的 JSD）全部按长度归一化。WebKD 的 Fig.2 给出直接反例：教师改写的 action token 的 per-token log-perplexity 为 1.05，低于学生自己文本的 1.13——per-token 尺度上最不外来的部分，正是序列级尺度上最不可能被整体发出的部分；我们实测 500-token 级动作的 $\kappa_{\text{total}}$ 可达 809 nats。WebKD 附录 E.3 已在"独立发射 + 加性 twin"假设下把部署发射概率写成片段连乘（Theorem 2），但其 premium 定义与 Corollary 2 的预算都是 per-token 的，且用途是**排序**而非**门控**；本文的贡献是直接**测量**真实动作的序列级发射概率并用它做门控。

### 主张 C：发射壁垒随动作长度线性增长
- **风险**：高。① "线性"在数学上平凡（$\log P=\sum_t\log p_t$；per-token NLL 近似与长度无关时总 NLL 对长度线性）；② 我们报的 $\text{corr}(\log L,\log P)=-0.772$ 是幂律口径，与"线性"不是同一命题；③ $n=17$；④ AR-OPD 已经实测了长度依赖的支持集缺口，2602.01523 已经给了长度比的三区相图。
- **最安全的表述（在补齐 §5.1.3 的统计之前）**：
  > 在 17 个修复动作上（长度 40–553 token，中位 240），$\log P(\text{emit }a^\star)$ 与动作长度强负相关（$\text{corr}(\log L,\log P)=-0.772$，$n=17$），长度是比 per-token 散度更强的预测因子。这与 $\log P(\text{emit})=\sum_t\log p_t$ 的结构一致：只要 per-token NLL 不随长度下降，序列级发射概率就随长度指数衰减。**我们不声称线性律**；线性拟合与幂律拟合的对比、以及控制 per-token NLL 后的偏效应，见附录 X。
  > 补齐统计后，可升级为："$\ell$ 对长度 $L$ 的回归斜率 $\hat c$（nats/token）与 $R^2$ 为 …，与'per-token NLL 与长度无关'的零假设一致（$p=$ …）"。
  > 同时必须引用 AR-OPD（长度依赖的 support gap，>1024 token 时最后 40% 显著上升；full-view 教师 pass@4 从 90.18% 掉到 9.09%）与 2602.01523（$\xi=H/\mathbb{E}[T]$ 三区），说明长度依赖的不可达性已有先例，我们的机制不同（连乘 vs hindsight 漂移）。

---

## 附：本次核实到的关键数字一览（可直接引用）

| 论文 | 数字 | 标注 |
|---|---|---|
| 2610.19834 WebKD | per-token log-PPL：学生文本 $\approx1.13$ / 教师改写 $\approx1.90$ / WebKD 语料 $\approx1.25$；教师改写按组件 think $2.91$、plan $1.83$、memory $1.66$、**action $1.05$** | 【已核实全文，Fig.2 的 SVG alttext】 |
| 2610.19834 WebKD | Def.1 premium = **每 token** 超额 surprisal；Assumption 3 独立发射；Theorem 2 部署发射概率 = 片段连乘；Corollary 2 per-token premium budget | 【已核实全文】 |
| 2610.10478 | 决定性步 BPB $\rho=0.964$ vs 全步 $0.915$；"Raw likelihood is strongly affected by sequence length, confounding comparisons unless scores are length-normalized" | 【已核实全文】 |
| 2611.33148 CoT-Proxy | AppWorld Qwen3-4B TGC：初始 $7.3\pm1.9$、action-only $17.9\pm1.6$、full-CoT $29.2\pm3.3$、CoT-proxy $34.5\pm3.7$；域内 replay 使 action-only 回到 $7.3\%$；闭源教师 action-only $7.3\to35.1$、CoT-proxy $48.2$ | 【已核实全文】 |
| 2605.17873 HinT-SD | AppWorld Avg@4 $9.74\to18.46$、Best@4 $19.32\to31.11$；BFCL v3 Avg@4 $31.56\to41.88$ | 【已核实全文】 |
| 2611.16174 JudgeMix | 9B：降低"已正确步"的监督权重单调提升性能；2B：存在甜点（具体 $w$ 值未提取到） | 【已核实全文（定性）】 |
| 2609.35319 OG-OPD | "large gaps can be benign, while small gaps can be outcome-critical"；相对 vanilla OPD $+3.6\sim17.7$pp，相对最强 baseline 至多 $+7.0$pp；明确保留原 token 归一化 | 【已核实全文】 |
| 2606.10385 AR-OPD | full-view 教师 pass@4 从短桶 $90.18\%$ → 768–1024 token 桶 $9.09\%$；Support Gap 在 >1024 token 序列的最后 40% 显著上升；长 rollout 上 $+5.1$（512–768）/$+7.2$（768–1024）点；比 Full OPD $+2.3$、比 SFT $+7.9$；shortcut 事件减少 21.7% | 【已核实全文】 |
| 2612.31820 | "different enough to be informative, yet close enough to be learnable"；短 SFT 后低 JSD 预测更大 OPSD 增益，过训练后相关性减弱/反转；LD-SFT 上调低散度 token | 【已核实全文（相关系数数值被 HTML 剥离）】 |
| 2602.01523 | $\xi=H/\mathbb{E}[T]$；deficient/balanced/ample 三区；最优 $\xi\in[1.5,2.0]$；"SFT/蒸馏把任务推向 balanced-to-ample 区"；附录 F 给出 SFT 次优性界 | 【已核实全文】 |
| 2612.02327 | Visibility：低于 $\sim1/n$ 的正确模式可被抹掉；Feasibility frontier：$n\,c\,p_0$ 过常数才可行，直接后训练对 needle 目标指数不可行；Internalization dichotomy（表示度内/外）；dynamical internalization trap | 【已核实全文】 |
| 2612.30546 InScribe | Terminal-Bench 2.0 比 Stock RL $+7.49$pp、SWE-bench Verified $+6.74$pp；Stage II 只训练"两套 harness 下都未解决"的任务；**无可学性/似然门** | 【已核实全文】 |
| 2612.11322 | Qwen3-1.7B 蒸自己 RL 教师：top-16 overlap $0.9816$、KL $0.0016$；蒸 4B-RL/8B-RL：overlap 停在 $\sim0.75$、KL $0.2907/0.1665$ | 【已核实全文】 |
| 2607.23364 | 不可能性定理：梯度无偏 与 长度不变 不可兼得；$f_\alpha(L)=L^{\alpha-1}$，$\alpha=0$ GRPO、$\alpha=1$ Dr. GRPO；Dr. GRPO 的长度偏置让长轨迹按长度比主导梯度 | 【仅摘要】 |
| 2612.28456 | pooled loss（不把 action/observation 的 token 平均解耦）使 ScienceWorld 三 seed 成功率低 $14.05$pp；对齐目标在未见 SQL 库上 $+4.48$pp | 【仅摘要】 |
| 2608.09826 SKALD | 退火倾斜目标下调"学生似然极低"的教师偏好 token；GRPO 之上 avg@8 $+2.46$（0.6B）/$+4.85$（1.7B）/$+12.01$（4B） | 【仅摘要 + 全文片段】 |
| 2606.18216 ZPPO | ZPD 命名先占；判据 = 学生平均 rollout 准确率 $<1/2$（单侧）；难题在"毕业"前持续可采样 | 【仅摘要】 |
| 2605.27765 SC-SDPO | 用 $[\hat p(1-\hat p)]^{1/2}$ 加权恢复难度甜点；Qwen3-8B $+3.2/+4.3$、OLMo-3-7B $+1.8/+3.0$ | 【仅摘要】 |
| 2605.05112 | 二值奖励信号在 50% 通过率附近最强（四判据）；SWE-bench Verified 2.01×/1.55× 加速，14B 峰值 $0.274\to0.295$ | 【仅摘要】 |
| 2605.11458 ATESD | 师生 mismatch 随教师看到的特权推理量**单调增长**；Qwen3-1.7B/4B/8B 相对 OPSD $+0.95/+2.05/+2.33$ | 【仅摘要】 |
| 2604.08880 | CoT 蒸馏常比蒸馏前更差；现实设定下 capacity gap 不一致占主导 | 【仅摘要】 |
