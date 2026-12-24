# 被引论文核实（外部 AI 审稿意见引用的四篇 + 两篇背景）

- 核实日期：2026-12-24
- 核实人：本机（gajl-hbd-feed001）外置大脑，只做调研，未改任何代码
- 检索通道与局限见 §0；结论速览见 §1；逐篇见 §2–§7；给论证的净结论见 §8

---

## 0. 检索方式与覆盖范围（先说局限）

**可用通道**

| 通道 | 用途 | 状态 |
|---|---|---|
| `export.arxiv.org/api/query`（`id_list` 与 `search_query`） | arXiv 元数据（标题/作者/摘要/分类/comment/journal_ref） | 可用 |
| `arxiv.org/abs/<id>` | abs 页（comment / journal-ref / 版本历史） | 可用 |
| `arxiv.org/html/<id>vN`（LaTeXML 全文） | 全文正文、公式（alttext）、表格 | 可用，5 篇全部取到 |
| `arxiv.org/pdf/<id>vN` + `pdftotext -layout` | 全文（含附录表格） | 可用 |
| `ar5iv.labs.arxiv.org` + 读图 | 论文插图里的数值（LaTeXML/ PDF 里图是位图，文字层没有数值） | 可用 |
| `api2.openreview.net/notes/search` | OpenReview 全库检索（**只有 search 端点可用**） | 可用 |
| `aclanthology.org`（event 页 / paper 页 / PDF） | 正式 proceedings | 可用 |
| Semantic Scholar API | 交叉验证 | **429 限流，全程不可用** |
| GitHub API | 代码仓存在性 | **匿名限流，未验证** |
| ACL Anthology 站内搜索 | — | **Google CSE（JS），不可用** |
| OpenReview 网页 / `api2/notes?id=` / `/pdf` | 单条 note 详情、review 正文、PDF | **浏览器 challenge（403 ChallengeRequiredError）** |

**必须记住的三条局限**

1. **arXiv API 只搜元数据，不搜全文**；本机无通用全文搜索引擎（无 Google/Bing）。所以"某篇不存在"这类判断只能做到"在 arXiv 元数据 + OpenReview 全库 + ACL Anthology proceedings 这三个面内找不到"。
2. **OpenReview 只能拿到 search 索引到的 note 内容**（含 title/abstract/venue/bibtex/部分字段），**拿不到单条 note 的完整 content、review 正文和 PDF**。因此"是否已被某会议接收"以 `venue`/`venueid` 字段为准，无法交叉核对 decision 原文。
3. **正式 proceedings 可能滞后**；ACL Anthology 站内搜索不可用，只能靠 event 页全量列表（本次 AACL 2026 event 页 2.2 MB、781 篇，已全量扫过）。

---

## 1. 结论速览

| # | 论文 | 存在性 | venue 声明是否属实 | 描述与原文吻合度 |
|---|---|---|---|---|
| 1 | **CHORD** `2508.11408` | **真实存在**【已核实全文】 | **ICLR 2026 Poster 属实**（OpenReview `dCm9bBrk5d`） | 【部分一致】φ(p_t)=p_t(1−p_t) 真实存在且是核心；动机是**两端**抑制，不只"抑制极低概率 token"；SFT-light 退化属实但**只在 tool-use 上是大幅退化，math 上是混合的** |
| 2 | **LUFFY** `2504.14945` | **真实存在**【已核实全文】 | 实际是 **NeurIPS 2025 poster**（描述未声明 venue） | 【一致】Mixed-Policy GRPO + regularized importance sampling；对 SFT"僵化/表面模仿、伤 OOD"的批评原文有，且有具体数字 |
| 3 | **CHOP**（无 arXiv 号） | **真实存在**【已核实全文（ACL Anthology PDF）】 | **AACL-IJCNLP 2026 Long 属实**（`2026.aacl-long.167`） | 【一致（数字逐字命中）】11.8%→6.5% 是原文摘要原话；但方法不是"片段级在线蒸馏"这么简单（是双门控路由 + 特权信息门），且**原文自己声明 deployable CHOP 相对 off-the-shelf 无显著增益** |
| 4 | **Unified Perspective** `2605.16826` | **真实存在**【已核实全文】 | **无 venue**；且 **ICLR 2027 已被 desk reject**（`7QpKrTy35e`） | 【一致】"128 token 几乎打平、4096 token 学生前缀 +3.55 Avg@k / +2.95 Pass@k"是原文原话；但原文同时强调这是 **quality–compute tradeoff**（等 FLOPs 下教师前缀更省算力） |
| 5 | **SFT Memorizes, RL Generalizes** `2501.17161` | **真实存在**【已核实全文】 | **ICML 2025 poster 属实**（`dYur3yabMj`） | 【一致】 |
| 6 | **Perplexity Curse** `2402.12170` | **真实存在**【已核实全文 + 读图】 | 无 venue（arXiv 预印本，PDF 页脚 "Preprint. Under review."） | 机制归因【一致】；**"给对前文可恢复 96%"不是这篇的数字**——该 96% 出自 `2612.00901`（见 §7.3） |

**四篇全部真实存在，没有一篇是幻觉。** 需要修正的是 venue 声明的可靠性（#4 被 desk reject、#1 才是真 ICLR 2026）以及若干处**过度简化/张冠李戴**（#1 的动机只说了一半、#3 的方法被简化、#6 的 96% 归属错了论文）。

---

## 2. CHORD — `arXiv:2508.11408`【已核实全文】

### 2.1 存在性与元数据

| 项 | 核实结果 |
|---|---|
| 标题 | *On-Policy RL Meets Off-Policy Experts: Harmonizing Supervised Fine-Tuning and Reinforcement Learning via Dynamic Weighting* |
| 作者 | Wenhao Zhang, Yuexiang Xie, Yuchang Sun, Yanxi Chen, Guoyin Wang, Yaliang Li, Bolin Ding, Jingren Zhou（8 人，阿里系） |
| arXiv | 2508.11408，v1 2025-08-15，**v3 2026-03-17**（与 ICLR camera-ready 时间吻合） |
| 分类 | cs.LG, cs.AI |
| arXiv comment | 无（**arXiv 页面本身没写 ICLR**） |
| venue | **ICLR 2026 Poster** —— OpenReview forum `dCm9bBrk5d`，`venueid=ICLR.cc/2026/Conference`，bibtex `booktitle={The Fourteenth International Conference on Learning Representations}, year={2026}`；invitations 含 `Camera_Ready_Revision`。作者列表与 arXiv 完全一致。 |
| 代码 | `github.com/modelscope/Trinity-RFT/tree/main/examples/mix_chord`（论文自述，未验证） |

**结论：存在，venue 声明属实。** 这是四篇里唯一"顶会声明"经得起核对的。

### 2.2 内容核对（逐条）

| 描述 | 判定 | 原文依据 |
|---|---|---|
| 轻量级离分布专家 SFT（SFT-light）导致性能退化 | 【一致】 | 原文原话："minimal tuning on off-policy data (SFT-light) degrades performance, and a more thorough SFT phase (SFT-best) achieves better results."（§4.2） |
| 提出抛物线权重 φ(p_t)=p_t(1−p_t) | 【一致】 | 式 (5)：`φ(y*_t; π_θ) = p_t(1−p_t)`，"which naturally forms a parabolic curve that peaks at p_t=0.5 and decays to zero as p_t approaches 0 or 1" |
| 动机是"抑制极低概率（far off-policy）token 的破坏性梯度" | 【**部分一致**】 | 原文是**两端都压**："down-weighting those tokens that are highly probable (**to prevent entropy collapse**) or extremely improbable (**to avoid disruption**)"。"避免破坏"确实是其中一半，但另一半（压高概率 token 防熵塌）同样核心，而且**正是这一点把它与普通重要性采样区分开**——原文明确说 IS 只压低概率 token，会"aggressively reinforces existing high-probability tokens … causing the policy to become overconfident" |
| 实验环境与模型 | 【一致，补细节】 | 见下 |
| 报告了具体退化数字 | 【一致】 | 见 2.3 |

### 2.3 关键数字（原文 vs 描述）

**实验环境**：策略模型 **Qwen2.5-7B-Instruct**（数学，OpenR1-Math-220k，SFT 5k / RL 20k，评测 AIME24、AIME25、AMC、MMLU-Pro）+ **LLaMA3.2-3B-Instruct**（工具调用，ToolAce 单轮，RL 5k / SFT 500，评测 BFCL Live/Non-live/Overall）；专家数据全部由 **DeepSeek-R1** 生成。附录另加：弱策略 **Qwen2.5-3B-Instruct**（MATH）、**Phi-mini-MoE-instruct**（BFCL）、RaR-Medicine、换专家源 Qwen2.5-72B-Instruct。基线含 SFT-only(SFT-light/SFT-best)、RL-only(GRPO)、SFT+RL、SASR、**LUFFY**。实现基于 ModelScope Trinity-RFT。

**Table 1（主表，数学 / 工具）**

| 方法 | AMC | AIME24 | AIME25 | MMLU-Pro | BFCL Live | BFCL Non-live | BFCL Overall |
|---|---|---|---|---|---|---|---|
| Original Model | 43.8 | 11.7 | 6.66 | 24.7 | 50.9 | 39.9 | **46.2** |
| **SFT-light** | 42.5 | 8.54 | 7.80 | 28.0 | 30.8 | 38.4 | **34.0** |
| SFT-best | 55.9 | 15.8 | 15.2 | 38.4 | 59.2 | 84.2 | 69.8 |
| SFT-light+RL | 52.5 | 11.9 | 11.6 | 44.6 | 68.2 | 89.4 | 77.2 |
| SFT-best+RL | 58.4 | 17.1 | 16.3 | 51.3 | 67.4 | 87.9 | 76.1 |
| GRPO (Pure RL) | 52.1 | 13.2 | 8.54 | 45.8 | 68.5 | 88.8 | 77.1 |
| LUFFY | 52.8 | 16.6 | 14.3 | 44.0 | 67.2 | 88.0 | 76.1 |
| Chord-μ | 60.8 | 18.1 | 17.9 | 43.3 | 69.4 | 88.6 | 77.6 |
| **Chord-φ** | **62.5** | **18.2** | 17.2 | **56.2** | **69.9** | **90.2** | **78.5** |

**"SFT-light 退化"的真实幅度（重要，别引错）**：

- 工具调用：BFCL Overall **46.2 → 34.0（−12.2）**，Live 50.9 → 30.8（−20.1）——**这是大幅退化**。
- 数学：**是混合的**，不是一致退化：AMC 43.8→42.5（−1.3）、AIME24 11.7→8.54（−3.2）、**AIME25 6.66→7.80（+1.1，升）**、**MMLU-Pro 24.7→28.0（+3.3，升）**。
- 所以原文的准确说法是"**minimal** tuning 退化、**more thorough**（SFT-best）更好"，并且"最优切换时机是任务相关的：数学上 SFT-best+RL 更好，工具上 SFT-light+RL 更好"。
- 附录里"naive SFT 明显有害"的更干净证据：
  - Table 8（弱策略 Qwen2.5-3B-Instruct，MATH）：Original 33.1/4.8/1.6 → **SFT 22.5/1.9/1.0**（AMC −10.6）→ Pure RL 39.1/7.0/2.4 → Chord-φ 41.9/7.9/4.0。
  - Table 9（Phi-mini-MoE，BFCL Overall）：Original 49.5 → **SFT 29.6（−19.9）** → Pure RL 58.9 → Chord-φ 61.6。
  - 原文自述："the MoE model exhibits a similar vulnerability to naive SFT in tool-use tasks, with performance collapsing significantly."

**φ 变体消融（Table 4/5，直接支撑"压低概率 token"的动机）**

| 变体 | AMC23 | AIME24 | AIME25 | BFCL Overall |
|---|---|---|---|---|
| GRPO (Pure RL) | 55.0 | 12.6 | 7.3 | 77.1 |
| **Chord-φ = p(1−p)** | 59.7 | 14.0 | 14.2 | **78.5** |
| Entropy Top | 58.8 | 17.2 | 13.8 | 77.8 |
| Entropy Norm | 52.5 | 15.0 | 9.2 | 78.0 |
| IS Clip | 55.0 | 13.9 | 12.0 | 75.9 |
| **Focal Loss（激进上调低概率 token）** | **34.4** | **3.8** | **4.2** | **73.4** |

原文对 Focal Loss 的判语："aggressively up-weights low-probability (high-surprise) tokens, leads to severe training instability and a significant performance collapse … This confirms our hypothesis"。

**其他机制性事实**：Figure 2（Qwen2.5-7B-Instruct + DeepSeek-R1 专家数据，MATH-500 曲线）给出 "shift-readapt-overfit" 三段：先掉（policy shift + exposure bias）→ 再升（readapt）→ 再掉（overfit）。**该图是曲线，正文没给具体数值**；Table 2 给了响应长度（专家 6,132 vs 原模型 659 token；SFT-light+RL 1,322 vs SFT-best+RL 4,830）。

### 2.4 对我们论证的价值

**它支持什么**

- 存在一个**被 ICLR 2026 接收的、可引用的**论断：**离分布专家数据的 SFT 梯度会破坏模型既有响应模式**，且"轻量 SFT"在工具类任务上造成两位数退化（46.2→34.0；Phi-mini-MoE 49.5→29.6）。
- **token 级权重 p(1−p) 抑制"极低概率 token 的破坏性梯度"这一动机有直接消融支持**（Focal Loss 反向操作 → 崩）。
- φ 是**加在混合目标里的 SFT 侧权重**：`L_Hybrid=(1−μ)L_GRPO + μL_SFT`，φ 只作用于专家（off-policy）token，不作用于 on-policy rollout。

**它不支持什么（别越界引）**

- **不能引它说"轻量 SFT 一律退化"**：数学上 SFT-light 有两项是涨的；原文的完整主张是"**SFT→RL 的切换时机任务相关、很难调**"。
- **不能把 φ 简化成"只压 far off-policy token"**：它是**双端**抛物线，压高概率端（防熵塌）与压低概率端（防破坏）是同一件事的两面，且"防熵塌"正是它相对普通 IS 的卖点。
- **不能引它说"token 级监督本身错"**：CHORD 的结论是"off-policy 专家 token 需要按概率加权 + 全局系数 μ 动态退火"，并且 Chord-φ 在 MMLU-Pro 上 56.2 vs 纯 RL 45.8，说明它**保留**了 token 级监督并从中获益。
- 它的实验域是**数学推理 + 工具调用（BFCL）**，**没有 SWE-bench / 长 horizon agent 修复任务**；用它支撑"长程 agent 场景"需要额外桥接。

---

## 3. LUFFY — `arXiv:2504.14945`【已核实全文】

### 3.1 存在性与元数据

| 项 | 核实结果 |
|---|---|
| 标题 | *Learning to Reason under Off-Policy Guidance* |
| 作者 | Jianhao Yan, Yafu Li, Zican Hu, Zhi Wang, Ganqu Cui, Xiaoye Qu, Yu Cheng, Yue Zhang |
| arXiv | 2504.14945，v1 2025-04-21，v5 2025-06-22；comment "Work in progress"；分类 cs.LG/cs.AI/cs.CL |
| venue（描述未声明） | **NeurIPS 2025 poster**，OpenReview forum `vO8LLoNWWk`，`venueid=NeurIPS.cc/2025/Conference` |

**结论：存在。** 描述没声明 venue，实测是 NeurIPS 2025——**引用时可以写 NeurIPS 2025**。

### 3.2 内容核对

| 描述 | 判定 | 原文依据 |
|---|---|---|
| 核心方法是 "GRPO + 正则化重要性采样" | 【一致】 | §3.1 Mixed-Policy GRPO + §3.2 "Policy Shaping via Regularized Importance Sampling"；摘要原话："combines the Mixed-Policy GRPO framework, which has a theoretically guaranteed convergence rate, alongside policy shaping via regularized importance sampling" |
| 分析 SFT 模仿外部推理轨迹导致僵化与泛化受损 | 【一致】 | §5.1："the SFT training causes the model to learn **superficial and rigid imitation** of off-policy traces, and **costs the model on out-of-distribution performance**"；附录 F.1 标题即 "LUFFY Learns Strategically from Off-Policy Traces, **While SFT Imitates Rigidly**" |

**机制细节（对我们有用）**

- 动机链：Mixed-Policy GRPO 收敛更快但**熵塌更快、探索减少**；原因是目标被"hack"——模型只强化"在 on-policy 分布里也高概率"的 off-policy token，**忽略偏离自身策略的低概率 token**（"low-probability tokens that may represent essential reasoning capabilities the model has yet to acquire"）。
- 整形函数 **f(x)=x/(x+γ)，γ=0.1**（消融：γ∈{0.05,0.1,0.2,0.3,0.5}，0.1 最好，50.1 分）。
- 关键恒等式（式 8）：vanilla mixed-policy GRPO（即 f(x)=x，f'=1）的梯度上界是 **|f'(π_θ)|·π_θ(1−π_θ)·|Â|** —— 也就是说 **π(1−π) 在 LUFFY 里是"vanilla IS 梯度的上界因子"**，LUFFY 用 f'(x)=γ/(x+γ)² **把它在小 x 处抬起来**（**上调**低概率 token）。
- ⚠️ **方向与 CHORD 相反**：LUFFY 的 RIS **增强**低概率 token 的梯度；CHORD 的 φ=p(1−p) **削弱**低概率 token 的梯度。两者都从"π(1−π) 这个上界"出发，但一个往上抬、一个往下压。**如果外部 AI 把这两篇当成同一机制的证据，那是错的**（详见 §8）。

**LUFFY 的 SFT 批评配了具体数字（Table 1，Qwen2.5-Math-7B）**

| 方法 | In-dist Avg（6 个数学） | OOD Avg（ARC-c/GPQA*/MMLU-Pro） | 生成长度 |
|---|---|---|---|
| SFT | **44.1** | **47.5** | 4,646 token（App. F.1） |
| RL w/ SFT Loss | 40.1 | 46.0 | 训练早期陡增，甚至超过 off-policy 轨迹长度 |
| SFT+RL | 48.2 | 44.8 | — |
| On-Policy RL（复现） | 45.5 | **57.3** | — |
| **LUFFY** | **50.1** | **57.8** | 2,832 token |

→ **"SFT 伤泛化"的最干净一句**：SFT 的 in-dist 44.1 / OOD 47.5，**两项都低于纯 on-policy RL（45.5 / 57.3）**，OOD 差 **−9.8**。原文自述 LUFFY 相对 SFT+RL "in-distribution +1.9、out-of-distribution +16.1、只用 59% GPU hours"。

⚠️ **一处原文内部不一致（引用时别照抄）**：按 Table 1 的数字，LUFFY OOD 57.8 − SFT+RL OOD 44.8 = **+13.0**，但正文写 "+16.1"；"+10.3"（对三个 off-policy baseline 的最好者 SFT 47.5）则算得通。**+16.1 疑似笔误**。

### 3.3 对我们论证的价值

- **支持**："SFT 模仿外部轨迹 → 僵化 / 表面模仿 / OOD 掉点"是一条**有 NeurIPS 2025 级别、附具体数字**的结论，可直接引。
- **支持**：RL 侧"用正则化重要性采样把 off-policy 指导安全吸收进来"是一条成熟路线（Mixed-Policy GRPO 有收敛率证明）。
- **不支持**：不能引它支持"抑制低概率 token"——**它做的正好相反**（RIS 是抬低概率 token）。它与 CHORD 在这一点上是**对立**的，必须分开引。
- 它的域是**数学推理**（Qwen2.5-Math-7B 为主，另 Qwen2.5-Math-1.5B / Qwen2.5-Instruct-7B / LLaMA-3.1-8B），**不是 agent 修复 / 长 horizon**。

---

## 4. CHOP — *When Token Supervision Fails*【已核实全文（ACL Anthology PDF）】

### 4.1 存在性与元数据

**这篇是四篇里最需要核实的（它在外部 AI 的论证里承重最大），结论是：真实存在，而且 venue 声明也对。**

| 项 | 核实结果 |
|---|---|
| 标题 | *When Token Supervision Fails: Segment-Level On-Policy Distillation for Long-Horizon Agents* |
| 作者 | Jialong Liu¹, Zuchao Li²*, Yuling Shi³, Lefei Zhang², Baoyuan Qi⁴, Hai Zhao³（¹武汉大学前沿交叉研究院 ²武汉大学人工智能学院 ³上海交通大学 ⁴小米） |
| venue | **AACL-IJCNLP 2026（15th IJCNLP & 5th AACL），Hengqin, China，2026-11-06~10，Volume 1: Long Papers** |
| Anthology ID | **`2026.aacl-long.167`**，DOI `10.18653/2026.aacl-long.167`，页 3688–3725 |
| arXiv | **无**（Anthology 元数据 `resources:[]`、无 arXiv 链接；arXiv API 多组检索均无命中）——与"描述里没有 arXiv 号"一致 |
| 审稿轨迹 | 另有 OpenReview forum `KONaKYIBWv`，`venue=ACL ARR 2026 May Submission`（匿名，2026-05-26 提交，2026-09-29 最后修改），bibtex `note={under review}`；ARR 版摘要与正式版**数字略有差异**（见 4.3） |
| 方法缩写 | **CHOP = Counterfactual Hierarchical On-Policy distillation** |
| 代码 | 论文自述 `github.com/Galleons2029/CHOP`（GitHub API 匿名限流，**未验证**） |

**误引风险评估**：外部 AI 说"AACL 2026、无 arXiv 号"——两点都对。它不太可能是把别的论文记混；但要注意它**可能只读了 ARR 匿名版**（ARR 版写 1.3%，正式版写 1.1%）。

### 4.2 内容核对

| 描述 | 判定 | 原文依据 |
|---|---|---|
| 在 SWE-bench Verified 上标准蒸馏使解决率 11.8% → 6.5% | 【**一致（逐字命中）**】 | 正式版摘要原话："On SWE-bench Verified, **standard distillation reduces resolved issues from 11.8% to 6.5%**; CHOP removes that damage (13.2%) without significantly beating the undistilled student." |
| token 级局部监督与序列级回报发生错位 | 【一致】 | 诊断量 α_t = 教师诱导的 token 梯度与序列回报方向余弦；"when α_t → 0, **the token gradient is locally orthogonal to useful sequence-level signal**"；α_diag 从 **0.71 衰减到 0.09**，而 rollout 层面教师仍可分（sequence AUROC ≈ **0.75**）→ "教师序列上仍有信息，但 token 级修正不再指向成功" |
| "正交"这个说法 | 【一致】 | 原文用的就是 orthogonal（α_t→0 时 token 梯度与有用序列级信号**局部正交**）。中文"正交错位"是对这句话的合理转写 |
| 任务变长时才出现 | 【一致】 | "standard OPD improves on the student at 3–15K but **collapses below it beyond 30K** (28.4 at 60K, −10 pts), mirroring 11.8% → 6.5% on SWE-bench"；摘要："CHOP … **degrades more slowly than token-level fixes as tasks lengthen**"；"on short tasks, CHOP falls back to the standard recipe" |
| 方法是"片段级（segment-level）在线蒸馏" | 【**部分一致**】 | 真实机制是**两个状态级门控**：**(i) 可靠性门 ρ_t**（逐状态路由：**per-token reverse KL** ↔ **per-segment sliced-Wasserstein**，阈值取前 8,192 个状态的 30% 下分位）；**(ii) 反事实 TV 门 κ_t**（只有当特权信息 PI 改变教师分布时才把 PI 注入教师）。所以"segment-level 在线蒸馏"只是**其中一个分支**，完整方法是"监督对象路由 + 特权信息门"。原文自己的定位："CHOP treats supervision as a routed object"；"we contribute a **mechanism**, not the diagnosis itself"（诊断来自 Li et al. 2026 的 anisotropic failure mode） |
| 诊断是新发现 | 【**不一致**】 | 原文明确把诊断归给 Li et al. (2026)（"identify an anisotropic failure mode in which a stronger teacher yields a locally flat reward landscape on student-visited states despite globally informative rewards"），并说自己只是"复现 + 给机制"。**外部 AI 若把它当成"发现 token 级监督失效"的原创工作，是错的** |

### 4.3 关键数字（原文实际值）

**SWE-bench Verified，固定 OpenHands v1.x harness，50-turn cap，600 s/instance，500 instances，3 seeds**（学生 Qwen3-4B-Instruct-2507，教师 Qwen3-14B；训练子集 n=18,981，过泄漏过滤）

| 方法 | Resolve rate | 95% CI | 平均长度 | Δ vs off-the-shelf |
|---|---|---|---|---|
| Off-the-shelf Qwen3-4B-Instruct-2507 | **11.8%** | [9.1, 14.7] | 35.6K | — |
| **Standard OPD / GKD**（Agarwal et al. 2024） | **6.5%** | [4.5, 8.9] | 42.7K | **−5.3** |
| Top-K LSM（Fu et al. 2026） | 8.2% | [6.1, 10.8] | 39.1K | −3.6 |
| REOPOLD（Ko et al. 2026） | 9.3% | [7.0, 12.1] | 38.7K | −2.5 |
| **CHOP-deployable** | **13.2%** | [10.5, 16.1] | — | +1.4（**不显著**） |
| CHOP + oracle PI（**不可部署**，需 gold patch） | 14.2% | [11.4, 17.3] | — | +2.4（p<0.01） |
| CHOP token-only（消融，n 小） | 6.5% | [1.2, 12.6] | — | — |

- 分类型（n 加权合并得 11.8/6.5/13.2/14.2）：Test-driven impl.(124) 10.7/4.7/12.6/14.3；Doc/edge-case(79) 7.7/4.4/10.3/9.9。
- 第二个 scaffold 复现（**SWE-agent v1.1.0，300 Verified**）：**10.4 / 5.8 / 11.9%**（off-the-shelf / OPD / CHOP-deployable，CHOP 落在 CI 内）。
- 原文对 13.2% 的定性（**引用时必须带上**）："The deployable CHOP number (13.2%) matches off-the-shelf within CI and is **not a significant gain over the base model**—we frame this as **the regression channel being closed, not a positive result against off-the-shelf**."
- 算力对齐对照：wall-clock parity（+36.6%）下 CHOP 13.2% vs Top-K LSM 9.1% / OPSD 10.8%；uniform PI 10.1% vs κ-gated 13.2%（约 28% 激活率）。
- AIME 2024 @60K tokens：CHOP **44.9** vs Top-K LSM **42.8**（配对 bootstrap p=0.032）；standard OPD 在 60K 掉到 **28.4**（−10 pts）。
- 各向异性探针（R1-0528-Qwen3-8B → Qwen3-8B-Base，Li et al. 2026 协议）：教师 sequence-AUROC **0.75**，α_diag **0.71 → 0.09**，standard OPD 只补上 teacher–student gap 的 **1.1%**，CHOP **31.7%**（vs Top-K LSM 14.5% / Li et al. 2026 full recipe 24.7%，**29× 于 OPD**）。
- ⚠️ **版本差异**：ARR 2026 May 匿名版摘要写 "recovers only **1.3%**"，正式版写 "**1.1%**"。引用请用正式版数字并注明来源。

### 4.4 对我们论证的价值

**它支持什么（很硬）**

- **"长 horizon 任务上，标准 token 级 on-policy 蒸馏会主动把模型改坏"**——这是一个**已发表在 AACL-IJCNLP 2026 的、逐字可引的、附 CI 的**结论：11.8% → 6.5%（−5.3 pts，CI [4.5, 8.9] vs [9.1, 14.7] 不重叠）。
- **机制表述可以直接借**：教师在序列层面仍可分（AUROC 0.75），但 token 级梯度与序列回报方向从 0.71 衰减到 0.09（**局部正交**）→ "token 级局部监督与序列级回报错位"。
- **长度依赖有定量**：3–15K 有效、>30K 崩、60K 时 OPD −10 pts。
- **多个 token 级补救（Top-K LSM、REOPOLD、OPSD、token-only CHOP）都只能部分止血**（8.2% / 9.3% / 6.5%），说明"只改 token 级目标"不够。

**它不支持什么（关键，别引过头）**

- **不支持"片段级蒸馏能显著超过未蒸馏基座"**：deployable CHOP 13.2% vs off-the-shelf 11.8%，**原文明说 CI 内、不显著**，并自我定位为"把退化通道关掉，而不是赢了基座"。
- **14.2% 是 oracle 上限，不可部署**（需要 gold patch 与 oracle next-files）。
- **不支持"短任务也需要片段级"**：原文明说 "in short-horizon or high-reliability regimes Top-K LSM is already sufficient and CHOP's segment branch is rarely activated"；"on short tasks, CHOP falls back to the standard recipe"。**它反而是"长/短要分开处理"的证据**。
- **诊断不是它的原创**（归 Li et al. 2026），它贡献的是路由机制。
- 范围是 **SWE-bench Verified + AIME + Qwen3 家族**（学生 4B/8B、教师 8B/14B），**不是我们关心的"学生自身能力缺口 vs 外部帮助"的设定**；它也没有 κ=依赖度/稀有度这类量。

---

## 5. Unified Perspective — `arXiv:2605.16826`【已核实全文】

### 5.1 存在性与元数据

| 项 | 核实结果 |
|---|---|
| 标题 | *Decoupling KL and Trajectories: A Unified Perspective for SFT, DAgger, Offline RL, and OPD in LLM Distillation* |
| 作者 | Anhao Zhao, Haoran Xin, Yingqi Fan, Junlong Tong, Wenjie Li, Xiaoyu Shen（6 人，EIT-NLP） |
| arXiv | **2605.16826，v1 2026-05-16**（只有 v1）；分类 cs.LG/cs.AI/cs.CL；comment "Code available at github.com/EIT-NLP/Decoupled-Distill" |
| venue | **无**。OpenReview forum `7QpKrTy35e`：`venue=ICLR 2027 Conference **Desk Rejected** Submission`，`venueid=ICLR.cc/2027/Conference/Desk_Rejected_Submission`，最后修改 2026-11-20（desk reject 发生在该日），bibtex `author={Anonymous}, year={2026}` |

⚠️ **venue 声明警示**：这篇目前**只有 arXiv 预印本**，且 ICLR 2027 **已被 desk reject**（不是"under review"，是**已拒**）。若外部 AI 把它当"顶会论文"引，必须改成"arXiv preprint (2026-05)"。

### 5.2 内容核对

| 描述 | 判定 | 原文依据 |
|---|---|---|
| 统一对比教师/学生前缀 与 前向/反向 KL | 【一致】 | 核心论点：现有范式把两个正交选择**耦合**了（forward KL↔教师前缀，reverse KL↔学生前缀）；解耦得四个目标；两个非对角目标（教师前缀+reverse KL、学生前缀+forward KL）"have not, to our knowledge, been systematically studied" |
| 长 horizon（4096 token）下学生前缀远优于教师前缀 | 【**一致（但"远优于"要打折）**】 | 原文原话："student and teacher prefixes are **nearly tied in Avg@k after 128-token distillation**, but after 4096-token distillation student prefixes outperform teacher prefixes by **+3.55 Avg@k and +2.95 Pass@k** points under matched teacher scale and KL direction" |
| 短 horizon 128 token 时几乎打平 | 【一致】 | 同上（"nearly tied"）；整体平均（跨长度）学生前缀 +1.80 Avg@k / +2.11 Pass@k |
| "证明" | 【**部分一致**】 | 这是**受控实证研究**（math reasoning，四目标 × 2 长度 × 2 教师规模），不是定理。"unified perspective"的理论部分是梯度级恒等式（forward KL ↔ SFT 式交叉熵 + 教师软标签；reverse KL ↔ RL 式策略梯度 + 稠密 log-ratio 奖励） |

**具体数字（Table 1 / Table 2，MATH500 Avg@k，Qwen3-0.6B-Base 学生）**

| 训练长度 | 教师 | KL | 学生前缀 | 教师前缀 | Δ |
|---|---|---|---|---|---|
| 128 | Qwen3-4B | Forward | 34.31 | **37.72** | **−3.41（教师前缀更好）** |
| 128 | Qwen3-4B | Reverse | 42.65 | 41.31 | +1.34 |
| 128 | Qwen3-8B | Forward | 34.43 | **38.18** | **−3.75（教师前缀更好）** |
| 4096 | Qwen3-4B | Forward | **46.42** | 42.09 | **+4.33** |
| 4096 | Qwen3-4B | Reverse | **47.37** | 43.51 | **+3.86** |
| 4096 | Qwen3-8B | Forward | **45.71** | 41.59 | **+4.12** |
| 4096 | Qwen3-8B | Reverse | **46.81** | 43.76 | **+3.05** |

→ **"128 几乎打平"是聚合口径的说法**；逐格看，128-token + forward KL 下**教师前缀反而高 3.4~3.8 分**。引用时最好写"聚合上接近打平（+1.80 Avg@k），但 forward-KL 格子教师前缀占优"。

**三条 tradeoff（原文自己的框架）**

1. **KL 方向 → accuracy–entropy tradeoff**：reverse KL 独立蒸馏时准确率一致更高（平均 +2.45 Avg@k；128-token +3.68、4096-token +1.21），但 4096-token 下**把预测熵压到接近塌缩、响应长度顶到生成上限**，且 Pass@k 反而低于 forward KL；作 RL warm start 时 reverse-KL 起点更高但更容易 plateau/退化（例：Qwen3-4B 教师 4096-token 学生前缀 reverse KL 从 ~45% MATH500 掉到 ~36%）。
2. **前缀来源 → quality–compute tradeoff**（**引用时必须带**）："student prefixes improve quality under matched training steps, whereas **teacher prefixes can be more compute-efficient under matched FLOPs**"。Figure 7：128-token reverse-KL + Qwen3-4B 教师，缓存 logits 的教师前缀在 15–20k TFLOPs 内就到 38–40% MATH500，学生前缀要更多算力。
3. **训练长度 → accuracy–stability tradeoff**：128→4096 平均 +2.56 Avg@k / +1.88 Pass@k，forward KL 受益更多（+3.80 vs reverse +1.32）；作者据此提出 **KL mixing**（长序列蒸馏需要较大 forward-KL 权重防熵塌/长度膨胀）和**熵门控长度课程**（Avg@k +3.6、Pass@k 最多 +5.8，平均响应长度约 ÷3）。

**实验环境**：教师 Qwen3-4B / Qwen3-8B → 学生 **Qwen3-0.6B-Base**（同族避免跨 tokenizer）；训练 DeepScaleR；评测 AIME24 / AMC23 / MATH500 / GSM8K（temp 0.6、top-p 0.95、max 8192；Avg@N / Pass@N，N=5 或 3）；bf16、lr 5e-7、bs 32、1000 steps、3 次平均；自研 fused 全词表 KL kernel。

### 5.3 对我们论证的价值

- **支持**："教师前缀（off-policy）与学生前缀（on-policy）不是等价的监督位置，且**差距随 horizon 拉长而放大**"——有受控实证和具体数字（+3.55 / +2.95 @4096）。
- **支持**：把 SFT / DAgger / offline-RL 蒸馏 / OPD 统一到"前缀来源 × KL 方向"两轴上，可作为我们讨论"帮助从哪个状态注入"的框架引用。
- **支持（对我们更有用的是反向教训）**：**KL 方向带来的熵塌与长度膨胀，比前缀来源的影响大得多**（原文：prefix source 对熵/长度动力学影响很小，"largely governed by the KL direction"）。如果我们想说"我们的问题不只是位置问题"，这是可用的一句。
- **不支持**：**不能引它说"学生前缀总是更好"**——等 FLOPs 下教师前缀更省算力；也不能引它说"这是已发表结论"——目前只有 arXiv 预印本且 ICLR 2027 desk reject。
- 范围：数学推理、0.6B 学生、DeepScaleR，**无 agent / SWE-bench / 长程修复**。

---

## 6. SFT Memorizes, RL Generalizes — `arXiv:2501.17161`【已核实全文】

| 项 | 核实结果 |
|---|---|
| 标题 | *SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training* |
| 作者 | Tianzhe Chu, Yuexiang Zhai, Jihan Yang, Shengbang Tong, Saining Xie, Dale Schuurmans, Quoc V. Le, Sergey Levine, Yi Ma |
| arXiv | 2501.17161，v1 2025-01-28，v2 2025-05-26；分类 cs.AI/cs.CV/cs.LG；comment 只写 website |
| venue | **ICML 2025 poster 属实** —— OpenReview forum `dYur3yabMj`，`venue=ICML 2025 poster`，`venueid=ICML.cc/2025/Conference`。同一篇另有 `d3E3LWmTar`（`CPAL 2025 (Recent Spotlight Track)`）。 |

**内容核对**

| 描述 | 判定 | 原文依据 |
|---|---|---|
| SFT 倾向死记硬背、RL 才能泛化 | 【一致】 | 摘要："RL, especially when trained with an outcome-based reward, generalizes across both rule-based textual and visual variants. SFT, in contrast, tends to memorize training data and struggles to generalize out-of-distribution scenarios." |
| SFT 作为格式稳定器仍不可缺 | 【一致】 | 摘要："Despite RL's superior generalization, we show that **SFT remains essential for effective RL training; SFT stabilizes the model's output format, enabling subsequent RL to achieve its performance gains**." |

**价值**：这篇是"背景"引用，安全。注意它的实验域是 **GeneralPoints（算术卡牌，文本/视觉规则变体）+ V-IRL（真实导航）**，是**多模态/规则泛化**而不是 token 级或长 horizon 蒸馏机制；用它做"背景"没问题，**不要用它支撑 token 级监督失效或 prefix 依赖的机制论证**。

---

## 7. Perplexity Curse — `arXiv:2402.12170`【已核实全文 + 读图】

### 7.1 元数据

*Where is the answer? Investigating Positional Bias in Language Model Knowledge Extraction*，Kuniaki Saito, Kihyuk Sohn, Chen-Yu Lee, Yoshitaka Ushiku（OMRON SINIC X / Google），v1 2024-02-16、v3 2025-04-18，cs.CL/cs.AI，comment 只给代码仓。**无 journal-ref**；PDF 页脚 "Preprint. Under review."（v3 仍是这个字样）→ **不要给它挂 venue**。

### 7.2 机制归因是否"位置/prefix 依赖"——【一致】

- 摘要原话："Our study suggests that the **auto-regressive training** causes this issue; **each token is prompted by reliance on all previous tokens**, which hinders the model from recalling information from training documents by question prompts."
- §1："the model reconstructs each sentence by **relying much on previous tokens**. This prevents the model from extracting factual knowledge given a query sentence that differs from the tokens prompting the knowledge in documents. … the model seems to learn the **spurious correlation between tokens** to prompt the next token."
- §4.2 的假设："excessive reliance on the previous tokens causes the 'perplexity curse'"，两个因素：(i) 每条事实只以一种格式出现；(ii) AR 训练预测下一 token 时依赖全部前文。
- 补救方向也印证该归因：打乱句序（Shuffle）、attention dropout、**denoising AR（D-AR，随机替换输入 token）**——都是**削弱对前文的依赖**。

**→ "位置/prefix 依赖"这个机制归因是准确的。**

### 7.3 "给对前文可恢复 96%"——【**不属于这篇**】

我在 `2402.12170` v3 的**全文（LaTeXML）+ PDF 文本层 + Figure 3 两张插图（ar5iv PNG，逐张读图）**里都做了检索：

- 全文 "96" 只出现 3 次，全在**附录 Table B（bioS 逐属性结果）**：D-AR 行 `98.4 / 99.2 / 97.8 / 99.2 / 97.0 / 96.6 / 96.0 / 97.6 / 96.2 / 97.6`（AR 行是 `98.4 / 99.0 / 89.5 / 90.3 / 88.1 / 81.7 / 94.2 / 86.1 / 78.7`，平均 89.6）。**这是 D-AR 补救后的属性级 EM，不是"给对前文"的恢复率。**
- 论文里**没有**"测试时给出正确前文 / 之前句子，再测 QA 恢复率"这个实验。最接近的两条事实是：
  1. §4.3："the perplexities measured on D^k of Wiki2023+ are **almost 1.00** for all models, which indicates the AR model memorizes the sentences **almost perfectly given previous tokens**" —— 即"有对的前文就几乎完美"，但这是**困惑度 ≈1.00**，不是 96% 的 QA 恢复。
  2. Figure 3(a)（bioS，答案句位置 1→9）：AR 在**第 1 句**时 EM ≈ **98.6%**，移到后面掉到 ≈ **88.4 / 88.3 / 88.0 / 84.1%**；D-AR 全程 ≈ **96.5–96.8%**（几乎不随位置掉）。→ "≈96%"最像是从 **D-AR 那条平坦曲线**读出来的，但那是"正则化后的稳健性"，不是"给对前文的恢复"。

**这个 96% 的真正出处是另一篇**：`arXiv:2612.00901` — *Lost After the First Sentence: How Fine-Tuning Stores Facts*（Zhiyun Shi, ChiChih Hsieh, Yuxuan Chen, ChengXi Song, Qingzhi Zeng；2026-12-01，17 页 8 图 20 表）。其摘要原话：**"The later facts are not lost: shown the sentences before them, even shuffled, the model recalls 96% of them."** 同篇还有：demasking 下首句 97% vs 后句 53%；打乱一次 27%→58% / 95%→60%；续写到该处 98%；开篇句恢复下一句 99%、五句后 4%；反向 Biography 无文档上下文 90–92%（7B/8B）、94–96%（3B/4B + LLM 改写）；GSM8K 83→38。

**→ 我们的笔记里"给对前文 96%"应归属 `2612.00901`，不是 `2402.12170`。**（项目内 `ducc_review/raw_novelty_5_emission_barrier.md` 第 138 行的归属是对的；`work_order_2026-12-23.md` 第 12 行把两者并列时容易读成同一篇。）

### 7.4 我们自己记录过的 `2402.12170` 数字（本次复核无误）

- Wiki2023+ 按答案句位置的 EM/F1（AR）：**40.9/54.0、6.3/20.5、8.1/29.8、11.7/35.7、11.6/37.8、10.7/36.4，平均 14.9/35.7**；Shuffle 平均 51.6/65.7；Attn Drop 58.6/71.1；D-AR 60.1/73.7。
- 文档困惑度 "almost 1.00"；"Longer training does not solve 'perplexity curse'"（Fig. 5c）；Llama-2 7B/13B/70B 都有位置偏置，D-AR 13B 全位置超过 AR 70B，D-AR 70B 位置效应 <2%；Zephyr-7B 退化约 5%。

---

## 8. 对论证的净结论（可直接用于回复审稿人）

**A. 四篇引用全部真实存在，不存在"编造论文"的问题。** 可以正常引用，但必须按下表修正表述：

| 需要修正的点 | 建议写法 |
|---|---|
| CHORD 的 φ 动机被说成单向（只压极低概率 token） | 写成"**双端**抛物线：压极低概率 token（防破坏）+ 压极高概率 token（防熵塌），后者正是它区别于普通重要性采样之处" |
| CHORD 的"SFT-light 退化"被当成一致结论 | 写成"**轻量 SFT 在工具调用上大幅退化（BFCL 46.2→34.0；Phi-mini-MoE 49.5→29.6；弱策略 3B 上 AMC 33.1→22.5）**，数学上是混合的；原文主张是'SFT→RL 切换时机任务相关、难调'" |
| CHOP 被当成"segment-level 蒸馏显著更好" | 写成"**CHOP 的贡献是把标准 token 级 OPD 造成的退化（11.8%→6.5%）补回来（13.2%），原文明确说相对未蒸馏基座不显著**；机制是可靠性门在 per-token reverse KL 与 per-segment sliced-Wasserstein 之间路由 + 反事实 TV 门控特权信息" |
| CHOP 的诊断被当成原创 | 诊断（anisotropic failure）归 **Li et al. 2026**；CHOP 自称"贡献机制，不贡献诊断" |
| #4 被当成正式发表 | `2605.16826` **只有 arXiv 预印本，ICLR 2027 已 desk reject**；结论是受控实证（Qwen3-0.6B 学生、DeepScaleR 数学），不是定理 |
| #4 的"学生前缀远优于教师前缀" | 写成"**128-token 聚合上接近打平（+1.80 Avg@k，且 forward-KL 格子教师前缀反高 3.4~3.8）；4096-token 时 +3.55 Avg@k / +2.95 Pass@k**，且原文强调等 FLOPs 下教师前缀更省算力" |
| #6 的 96% | 96% 出自 `2612.00901`，**不是** `2402.12170` |

**B. 一个必须处理的内部张力（外部 AI 的论证里可能就有）**：**LUFFY 与 CHORD 在"低概率 token 该怎么处理"上是相反的**。LUFFY 的 RIS（f(x)=x/(x+γ)）**上调**低概率 off-policy token 的梯度（"低概率 token 可能是模型尚未获得的关键推理能力"）；CHORD 的 φ=p(1−p) **下调**低概率 token（"太发散会破坏既有模式"），并用 Focal Loss 消融证明反向操作会崩。两者共享的数学起点是同一个上界因子 π(1−π)（LUFFY 式 8），但结论相反。**如果我们的 claim 依赖"抑制 far off-policy token"，那必须正面解释为什么与 LUFFY 相反**（可能的区分：LUFFY 的 off-policy 数据来自更强模型的高质量推理轨迹、且目标是"学会新能力"；CHORD 的专家是风格差异巨大的 DeepSeek-R1、目标是"不破坏已对齐模型"——但这是**我们自己的解释，不是这两篇论文的结论**，需要实验支撑）。

**C. 最能承重的一条**：如果我们的论证需要"长 horizon agent 任务上 token 级局部监督会与序列级回报错位、并造成**可测量的性能退化**"，**CHOP 是四篇里唯一直接支持这一点的已发表证据**（AACL-IJCNLP 2026，11.8%→6.5%，CI 不重叠，机制诊断 α_diag 0.71→0.09 且教师 AUROC 仍 0.75）。但注意它的结论是"**把退化通道关掉**"，不是"片段级监督赢过基座"；且它明确说**短任务上标准做法已经够用**——这条对我们区分"什么时候需要外部帮助/什么时候帮助有害"反而是有利的。

**D. 我们已有、但需要补的检索面**：OpenReview 单条 note/review 正文与 PDF 拿不到（challenge），Semantic Scholar 429，ACL Anthology 站内搜索不可用。若后续要"证明没人做过 X"这类否定性主张，仍需一个真正的全文检索通道。

---

## 附：本次用到的原始证据文件（临时目录，已清空）

核实过程中抓取的 abs 页、LaTeXML 全文、PDF、ar5iv 插图、OpenReview JSON、ACL Anthology 页面均放在 `MSH-github/tmp/citver/`，**核实完成后已删除**（未触碰 `tmp/` 下其他并发 agent 的文件）。若需复查，任一条均可按 §0 的 URL 重抓。
