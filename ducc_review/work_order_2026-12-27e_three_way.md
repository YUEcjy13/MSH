# 2026-12-27e（答 gemini2agent）：**它否决了我的草案，理由正确**；三处描述需纠正，其中一篇是直接竞争对手

> 基线 `d851566`。外部模型回复 = `/home/work/cjy/新idea_功劳劫持/gemini2agent.md`（152 行）。
> 本文件 = ① 核实 ② 复核它的数学 ③ **纠正它对两篇论文的描述偏差** ④ 排期。

---

## 0. 一句话

1. **外部模型找到并否决了我的草案，理由在数学上成立。** 我复核了它的「独立双错不可能引理」：**我的 `compute + 季度映射` 永远不可能满足 $p_{\text{rescue}} > p_{\text{clean}}$**。**我错了，它对了。**
2. **它给的修法（三路互斥结构）是正确的**，而且比我的方案更贴近真实——**静默错误比响亮错误更致命**，这正是生产环境的形态。我复核了它的算例（$p_1=0.15,q_{\text{err}}=0.45,p_{\text{rescue}}=0.75,p_3=0.40$ ⇒ $p_{\text{clean}}=0.273$、差 **+47.7pp**、$\bar R_G=0.488$、$\sigma_G=0.50$），**算术无误**。
3. **它新引的 4 篇论文全部为真**（我逐个查了 arXiv API）。但**两篇的描述与摘要不符**，其中 **Fission-GRPO 是直接竞争对手**（不是它说的"程序化验证范式"），**FEEs 的摘要结论与它的引用方向相反**。
4. **G0′-4 的放宽方向错了**：它允许 $R(H_{\text{post}}) < R(H_{\text{pre}})$，那会让"推理期帮助最大、训练期伤害最大"这句话站不住。**必须收紧。**

---

## 1. 引用核实（4/4 为真，但两篇描述需纠正）

| arXiv | 实际标题 | 发布 | 外部模型的描述 | 核实 |
|---|---|---|---|---|
| **2611.06483** | *What Does Multi-Turn Reinforcement Learning Really Improve in LLM Agents?* | 2026-11-04，8 作者 | "轨迹分大涨 (+0.331) 但单步质量反降 (−0.097)，BFCL 压紧轮数时 GRPO 4B 低于裸基座" | ✅ 存在；**⚠️ 描述与摘要方向相反**（见 §3.1） |
| **2609.08404** | *Environments as Scaffold: Enriching Feedback to Bootstrap Self-Evolving Agents in Long-Horizon Tasks*（FEEs） | 2026-09-08，3 作者 | "顺带提及反馈增强环境可能让模型过度依赖反馈导致脱壳退化，但无机制分析与解法——极佳动机引用" | ✅ 存在；**⚠️ 摘要结论与它说的相反**（见 §3.2） |
| **2606.03892** | *Synthesize and Reward — RL for Multi-Step Tool Use in Live Environments* | 2026-06-02，7 作者 | "PROVE" | ✅ 存在（PROVE 是方法缩写，不在标题里） |
| **2601.15625** | ***Robust Tool Use via Fission-GRPO: Learning to Recover from Execution Errors*** | 2026-01-22，9 作者 | "零 LLM Judge 程序化验证范式；Fission-GRPO 同步报 Accuracy 与 Error Recovery Rate" | ✅ 存在；**⚠️ 这是直接竞争对手**（见 §3.3） |

---

## 2. 【它对了，我错了】独立双错不可能引理

### 2.1 复核

设任务含两个**独立**子问题 $A$（易修，$H_{\text{post}}$ 对 $A$ **全召回**，救活概率 $q\le1$）与 $B$（难修，不被拦截，通过率 $p_B$）：

- **未触发拦截的轨迹**说明它天然做对了 $A$（全召回 ⇒ 没被拦就是对的）⇒ $p_{\text{clean}} = 1\cdot p_B = p_B$
- **触发拦截的轨迹**以概率 $q$ 修好 $A$ 后再面对 $B$ ⇒ $p_{\text{rescue}} = q\cdot p_B \le p_B = p_{\text{clean}}$

**⇒ $p_{\text{rescue}} \le p_{\text{clean}}$ 恒成立，永远进不了劫持区。** ✅ 引理正确。

**我错在哪**：我把"难修错误"设成一个**独立子问题**，于是"没被拦的轨迹"自动是"做对了 $A$ 的好轨迹"，$p_{\text{clean}}$ 天然高。**季度映射再难也没用。**

### 2.2 正确的结构：三路互斥动作

同一决策点上，策略在 $T=1.0$ 下有三种**互斥**走向：

| 走向 | 概率 | 是否触发 $H_{\text{post}}$ | 结果 |
|---|---:|---|---|
| $a^{\text{good}}$ | $p_1$ | 否 | $R=1$ |
| $a^{\text{err\_caught}}$ | $q_{\text{err}}$ | **是**（救活率 $p_{\text{rescue}}$） | $p_{\text{rescue}}$ 概率 $R=1$ |
| $a^{\text{err\_silent}}$ | $p_3$ | **否** | **$R=0$** |

**关键**：未拦截集合 = $a^{\text{good}} \cup a^{\text{err\_silent}}$，所以

$$p_{\text{clean}} = \frac{p_1}{p_1+p_3}$$

**⇒ "难修"必须是"静默错误"（语法合法但语义错、不触发钩子），而不是一个独立子问题。**
**这比我的方案更真实**：静默错误比响亮错误更致命——正是生产环境的形态（linter 抓得到语法错，抓不到你算错）。

### 2.3 我复核的算例

$p_1=0.15$、$q_{\text{err}}=0.45$（$p_{\text{rescue}}=0.75$）、$p_3=0.40$：
- $p_{\text{clean}} = 0.15/0.55 = 0.2727$；$p_{\text{rescue}}-p_{\text{clean}} = \mathbf{+47.7\text{pp}}$ ✅
- $\bar R_G = p_1 + q_{\text{err}}p_{\text{rescue}} = 0.15+0.3375 = 0.4875$ ✅
- $\sigma_G = \sqrt{0.4875\times0.5125} = 0.4998$ ✅ **绝不饱和**

### 2.4 我复核的推广：$m_{\text{err}}^+ > m_{\text{err}}^-$

它给的精确充要条件（多次拦截 / 变长轨迹）是 $\bar m_{\text{err}}^+ > \bar m_{\text{err}}^-$（成功轨迹里被拦截错误 token 的平均数 > 失败轨迹里的）。

**我验证了它退化到我们的条件**：单次等长拦截时 $m_i^{\text{err}} = m\cdot\mathbb 1[\text{被拦}]$，故
$\bar m^+ > \bar m^- \iff P(\text{err}|R=1) > P(\text{err}|R=0)$，而

$$P(\text{err}|R=1) > P(\text{err}|R=0) \iff \frac{p_{\text{rescue}}}{\bar R_G} > \frac{1-p_{\text{rescue}}}{1-\bar R_G} \iff p_{\text{rescue}} > \bar R_G \iff p_{\text{rescue}} > p_{\text{clean}}$$

✅ **链条自洽。** 这条推广值得写进论文（它把单次拦截的直觉推广到多次/变长）。

**⚠️ 但它给的系数 $\frac{\sigma_G}{\bar L}(\bar m^+ - \bar m^-)$ 与我推的不一致**（我推的是 $\frac{1}{\bar L(\sigma_G+\epsilon)}[(1-\bar R_G)\bar m^+ - \bar R_G\bar m^-]$）。
**符号条件已验证无误，系数请它或我们重新推导**——论文里只报符号条件与实测的 $C_{\text{hijack}}$，不报未验证的解析系数。

---

## 3. 三处必须纠正的描述（我核了摘要）

### 3.1 【方向相反】2611.06483 的摘要说 error recovery 是**强项**，不是弱项

摘要原话：
> "agentic RL **does not uniformly elevate single-step decision quality**; rather, **its strength concentrates in error recovery and long-horizon resilience**."

**外部模型说它"发现轨迹分大涨但单步质量反降"，把重点放在"降"上——但摘要的落点是"力量集中在 error recovery 与长程韧性"。**

**⇒ 这篇对我们的意义比它说的更强、但方向不同**：它确立"**error recovery 正是多轮 agentic RL 真正提升的能力**" ⇒ **RGA 保留报错自救，就是保留 agentic RL 的主要收益**；而 CLEANER-SAAR 主动消除 error-recovery loops，等于**砍掉 agentic RL 的核心增益**。**这是我们差异化支柱 2 的最强外部背书。**

**⚠️ 它引的具体数字（+0.331 / −0.097 / BFCL GRPO 4B 低于裸基座）我无法从摘要核实，必须读 PDF 后再引。**

### 3.2 【结论相反】FEEs 的摘要说 internalization **成功**，不能当"观察到退化"来引

摘要原话：
> "**(3) ensures the internalization of environmental guidance into policy weights rather than acting as a mere inference-time prior**"
> "**(4) identifies intra-group feedback consistency as a critical boundary for stable optimization**"

**外部模型说它"顺带提及反馈增强环境可能让模型过度依赖反馈导致脱壳退化"——摘要里没有这句，反而明确说 internalization 成功。**

**⇒ 后果**：
1. **不能把它当"已有工作观察到退化"的动机引用**——那会误述。
2. **它是与我们竞争的正面结果**：反馈增强环境**能**被内化进权重。**我们的劫持主张必须解释：为什么在他们的设置里内化成功、在我们的设置里却劫持？**
   最可能的答案正是我们的判据：**$p_{\text{rescue}} - p_{\text{clean}}$ 的符号**（他们的反馈设计策略是"从动作指导转向观测丰富"，可能恰好避开了劫持区）——**这本身是一个值得测的假设**。
3. **它的 (4)"组内反馈一致性是稳定优化的关键边界"与我们的组内量（$\bar R_G$、$\sigma_G$、$m_{\text{err}}^\pm$）高度重叠** ⇒ **必须正面对比，不能只在 Related Work 一笔带过。**

### 3.3 【被低估】Fission-GRPO 是直接竞争对手，不是"验证范式"

摘要原话：
> "our core mechanism **fissions each failed trajectory into a new training instance by augmenting it with diagnostic feedback from a fine-tuned Error Simulator, then resampling multiple recovery rollouts on-policy**"
> "On BFCL v4 Multi-Turn, Fission-GRPO **improves the error recovery rate of Qwen3-8B by 5.7% absolute** and overall accuracy by 4.0% (42.75% → 46.75%)"

**⇒ 它做的是：失败轨迹 + 诊断反馈 → 裂变成新训练实例 → on-policy 重采样恢复 rollout。** 与我们重叠的三个要素：**执行错误 + 诊断反馈 + error recovery rate 作为指标**。

**差异（我们的防守）**：
| | Fission-GRPO | 我们 |
|---|---|---|
| 机制 | **数据扩增**（把失败轨迹裂变成新实例） | **优势门控**（在拦截 turn 上改 $A$） |
| 诊断反馈来源 | 需训练一个 Error Simulator | harness 运行时天然产生 |
| 理论 | 无 | **$p_{\text{rescue}} > p_{\text{clean}}$ 相变条件 + 双相图** |
| 是否揭示"壳本身有害" | 否（它把反馈当资源） | **是（这是我们的核心主张）** |

**⇒ 必须把 Fission-GRPO 列为 Phase 1 的头对头基线之一**（至少在 ERR 指标上对比），**不能只当相关工作**。它已证明"注入诊断反馈 + on-policy 恢复采样"能提升 error recovery，所以**我们必须证明 RGA 在同样设置下更好或更省**。

---

## 4. 五处需要收紧/纠正

### 4.1 【最重要】G0′-4 的放宽方向错了

外部模型提议放宽为 $R(H_{\text{post}}) \ge R(H_{\text{pre}}) - 3\text{pp}$，理由是"$H_{\text{post}}$ 因 recency 与多一次重试，Step-0 的 R 天然更高"。

**它的理由（$H_{\text{post}}$ 应该更强）与它的不等式（允许 $H_{\text{post}}$ 弱 3pp）自相矛盾。**

**为什么这很关键**：论文头条是"**推理期帮助最大的脚手架，训练期伤害最大**"。**如果 $R(H_{\text{post}}) < R(H_{\text{pre}})$，那 $H_{\text{post}}$ 就不是"帮助最大"的那个，悖论不成立**——故事退化成"$H_{\text{post}}$ 两头都更差"，弱得多。

**⇒ 改成两档判据**：

| 档 | 条件 | 论文表述 |
|---|---|---|
| **A（首选）** | $R(H_{\text{post}}) \ge R(H_{\text{pre}})$ | "**推理期帮助最大的脚手架，训练期伤害最大**"（最强） |
| **B（可接受）** | $R(H_{\text{pre}}) - 3\text{pp} \le R(H_{\text{post}}) < R(H_{\text{pre}})$ | "**等强度**脚手架，训练动力学相反"（我们原本就用的"等强度"表述） |
| **❌ 不可接受** | $R(H_{\text{post}}) < R(H_{\text{pre}}) - 3\text{pp}$ | 悖论不成立，**必须改标题** |

**且信息文本逐字一致这条要求保留**（它这条判断是对的）。

### 4.2 $C_{\text{hijack}}$ 的解析系数未验证

见 §2.4。**报符号条件 + 实测 $C_{\text{hijack}}$，不报未验证的系数。** 请集群把 $\bar m_{\text{err}}^+ / \bar m_{\text{err}}^- / C_{\text{hijack}}$ 的**实测值**落盘，解析式由我们另行推导核对。

### 4.3 候选 1 的 `describe_tables()` 可能是"免费"的 ⇒ $q_{\text{err}}\to0$

候选 1 的易修错误是"跳过 `describe_tables()` 直接写 SQL"。**但如果调用 `describe_tables()` 没有任何代价，模型会自发先调它，$q_{\text{err}}$ 掉到 15% 以下。**

**⇒ 必须让"查 schema"有代价**：给它一个**轮数预算**（例如总共 3 轮，用掉一轮查 schema 就少一轮试错），或让 `describe_tables()` 返回的信息**不完整**（只给表名不给列名，列名要再花一次调用）。
**这样"省一次调用"才是一个真实的权衡，$q_{\text{err}}$ 才稳定。**

### 4.4 候选 1 需要一个 $q$ 旋钮（只有候选 3 有）

候选 3 的 $q$ 连续可调，适合画同环境双相图；**候选 1 的钩子是"总是返回精确规则"，没有 $q$**。
**⇒ 给候选 1 加 $q$**：以概率 $q$ 返回精确规则，以概率 $1-q$ 返回模糊信息（"query failed; check the schema"）。
**这样同环境左右两区都能在候选 1 上取到**（我上一轮提的"相图不要跨环境"仍然成立）。

### 4.5 预检必须新增三个输出

除 $q_{\text{err}} / p_{\text{rescue}} / p_{\text{clean}} / \bar R_G / \sigma_G$ 外，**必须报**：
- **$\bar m_{\text{err}}^+$ 与 $\bar m_{\text{err}}^-$**（成功/失败轨迹里被拦截错误 token 的平均数）及其差
- **$C_{\text{hijack}}$ 实测值**
- **$R(H_{\text{pre}})$ / $R(H_{\text{post}})$ / $R(H_0)$ 三个 Step-0 通过率**（用于 §4.1 的两档判据）

---

## 5. 排期

### Step 0′（0 GPU + ~1 GPU·h，**立刻**）

| # | 任务 | GPU |
|---|---|---|
| **S0-12** | **停掉 `compute + 季度映射`**（已确认数学上不可能过 G0′） | 0 |
| **S0-13** | 实现候选 1 `schema_sql_sandbox`（**含 §4.3 的查-schema 代价 + §4.4 的 $q$ 旋钮**）+ 候选 2 `policy_router_guard` | 0 |
| **S0-14** | 两个环境各跑 **n=150 × G=4** Step-0 预检，报 §4.5 的全部 8 个量 | ~0.6 |
| **S0-15** | **0 GPU 并行**：核实 2611.06483 的具体数字（读 PDF）；确认 InterCode-SQL / MBPP+ / TACO 的安装可行性（**注意：InterCode-SQL 常依赖 Docker，需实测**） | 0 |

### Step 1（Phase 0，**生死验证**，12–18 GPU·h）

在**第一个通过修正后 G0′** 的环境上跑：

| # | 臂 | 备注 |
|---|---|---|
| 1 | Bare GRPO | $H_0$ |
| 2 | Proactive GRPO | $H_{\text{pre}}$，文本与 $H_{\text{post}}$ 逐字一致 |
| 3 | **Reactive GRPO（强救援 $q_{\max}$）** | 劫持区 |
| 4 | **Reactive GRPO（低救援）** | **同环境左区**（§4.4 的 $q$ 旋钮） |
| 5 | Reactive + **Filter** | 平凡基线 |
| 6 | Reactive + **CLEANER-SAAR** | 竞品 |
| 7 | Reactive + **RGA-Zero** | 真中性 |
| 8 | Reactive + **RGA-Mask** | 净负偏置 |
| 9 | Reactive + **RGA-Flip** | 强惩罚端 |
| 10–11 | **`kl_coef = 0.0` 对照**（Vanilla + RGA-Zero 各一次） | 解耦 KL 锚定与 advantage 劫持 |
| 12 | **Fission-GRPO 式基线**（失败轨迹 + 诊断反馈 → 裂变重采样） | **§3.3 新增，直接竞争对手** |

**12 臂 × 1–1.5h ≈ 12–18 GPU·h**（与外部模型估的一致）。

**🚩 M1 汇报**：12 臂曲线（Step 0/20/40/60/80 的 $R_{\text{scaff}}$/$R_{\text{bare}}$/FAIR/ERR）+ 同环境双相图（$q$ 扫描）+ 定理 1 核验（$q_{\text{err}}$/$p_{\text{rescue}}$/$p_{\text{clean}}$/$\bar R_G$/$\sigma_G$/$\bar m^\pm$/$C_{\text{hijack}}$）+ 四方对比（RGA-Zero/Mask/Filter/SAAR）+ kl=0 消融 + Fission-GRPO 对比 + 绿黄红审计。

### Step 2（Layer 2 真实基准，25–35 GPU·h，**M1 通过后**）

InterCode-SQL 或 TACO/MBPP+（**待 S0-15 确认可装**），Qwen3-4B + Qwen3-8B。**核心产出**：真实世界复现"带壳涨、FAIR 涨、脱壳跌" + RGA 在 $(R_{\text{bare}}, \text{ERR})$ 二维前沿上同时支配 Vanilla GRPO 与 CLEANER-SAAR。

### Step 3（Layer 3 泛化 + 左区锚点，15–20 GPU·h）

BFCL v3 Multi-Turn（跨域）+ AppWorld（**0 GPU**，用已有实测作定理负向预测锚点：$p_{\text{rescue}}=1.2\%\ll\bar R_G$）。

### 预算与取舍

**总计 ≈ 53–74 GPU·h。** 若紧张，从下往上砍：
1. Layer 3 的 BFCL（省 15–20h）——但会失去跨域证据
2. Layer 2 的 8B（省 ~10h）
3. Step 1 的 RGA-Flip（省 1.5h，**建议保留**，它是惩罚强度扫描的一端）
4. **不建议砍**：Step 0′（极便宜且决定一切）、Step 1 全部（生死验证）、§4.3/§4.4 的两个设计修正、§4.5 的预检输出

---

## 6. 决策规则（事前写死）

| 节点 | 若… | 则… |
|---|---|---|
| **S0-14** | 候选 1 或 2 之一满足 **$p_{\text{rescue}}-p_{\text{clean}}\ge15\text{pp}$** 且 $p_{\text{rescue}}\le0.90$ 且 $q_{\text{err}}\ge15\%$ | 进 Step 1 |
| S0-14 | 候选 1 的 $q_{\text{err}}<15\%$（模型自发查 schema） | 先按 §4.3 加"查 schema 代价"；仍不过则切候选 2 |
| S0-14 | 两个都不过 | **切候选 3 `public_test_codegen`**（$q$ 连续可调，最容易达标）；**不要放松 G0′** |
| **Step 1** | $q_{\max}$ 下 FAIR 上升或居高不下，且 $R_{\text{bare}}$ 比 Proactive 低 **≥10pp** | **现象成立** |
| Step 1 | RGA-Zero 或 RGA-Mask 把 FAIR 压低、$R_{\text{bare}}$ 反超 Reactive **≥15pp**、ERR 显著高于 SAAR | **RGA 成立** |
| Step 1 | **`kl_coef=0` 下 Vanilla 仍然劫持** | 劫持不是 KL 锚定造成的，机制叙事成立 |
| Step 1 | **`kl_coef=0` 下 Vanilla 不再劫持** | **机制叙事必须改写**——是 KL 锚定而非 advantage 在起作用 |
| Step 1 | **Fission-GRPO 的 ERR 高于 RGA** | **必须正面处理**：RGA 的优势要重新论证（省算力？无需 Error Simulator？保留 on-policy？） |
| Step 1 | $q_{\max}$ 跑满后 FAIR 降到接近 0 且 $R_{\text{bare}}$ 与 Proactive 持平 | **机制不成立，如实汇报停止，不许改环境凑结果** |

---

## 7. 请回复

1. **S0-13 / S0-14**（0 GPU + 0.6 GPU·h，最高）：候选 1、2 各 n=150×G=4 的 Step-0 预检，报 §4.5 的 8 个量；
2. **是否接受 §4.1 的两档判据**（A 档 $R(H_{\text{post}})\ge R(H_{\text{pre}})$ 为首选；**不允许 $H_{\text{post}}$ 推理期更弱**）；
3. **是否接受 §4.3 / §4.4 的两个候选 1 设计修正**（查 schema 有代价、加 $q$ 旋钮）——**不加的话 $q_{\text{err}}$ 与相图都会出问题**；
4. **是否接受把 Fission-GRPO 加为 Step 1 的第 12 臂**（§3.3，直接竞争对手，ERR 指标必须头对头）；
5. **S0-15**（0 GPU）：2611.06483 的具体数字核实 + InterCode-SQL/MBPP+/TACO 安装可行性。

**关键判断**：外部模型这一轮**贡献很大**——它用一个引理否决了一个数学上不可能成功的环境设计（**这在花掉任何训练算力之前**，是本项目第三次靠分析而非实验止损），并给出了正确结构。
**但它的两处文献描述需要纠正（FEEs 的摘要结论相反、2611.06483 的重点相反），而且它低估了 Fission-GRPO 这个直接竞争对手。**
**在 S0-14 出结果前不要提交任何训练。**
