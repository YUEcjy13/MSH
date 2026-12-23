# raw_novelty_3_trigger_gate：触发器特异性硬门 / 「干净触发器≠有效」的新颖性与差异化调研

> 调研日期 2026-12-23。只读调研，未改任何代码。来源：arXiv API（export.arxiv.org，走代理）+ arXiv HTML 全文。
> 标注约定：【已核实全文】= 我抓了 HTML 全文并核对了该数字/表述；【仅摘要】= 只有 API 摘要；【推断】= 我的判断；【引用前期调研】= 引自 `ducc_review/raw_harness_side_effects.md`（2026-12-21），本轮未复核。
> 调研对象（我们的实测）：条件触发组件的触发器审计与接受门。
> 1) 只按失败侧出现率选触发器 → 选出 `Output`/`error`/`Traceback`/常见 API 名等通用 token；`Execution successful` 成功侧 11.94% vs 失败侧 9.99%（**lift 0.84 < 1**）。
> 2) 过宽触发器：dev_sel +1.49pp、22 个来源失败状态 +2.27pp（0 退化）过两道门，32 题面板 **−5.47pp**，其中 10 个「本来就能解」的任务 **−22.5pp**（33%→11%），触发 21–33 次/32 任务。
> 3) 自恢复：ReInBench 类工作 1403 个错误事件里 725 个自恢复（OSWorld 54.8%，中位 2–3 步）。
> 4) 干净触发器也不保证有效：recurrence 触发成功侧 0.56%、**lift 9.82**，过门，但任务级修复率 **0%**。
> 5) 我们把判据写成硬门：成功侧触发率 ≤10% 且 lift ≥2。

---

## 0. 结论速览（三条主张的判定）

| 我们的主张 | 判定 | 关键对手 |
|---|---|---|
| A. 触发器特异性必须是**接受硬门**（现有工作只当诊断指标） | **已被做过（强形式）/ 增量（我们的形式）**。前期调研的「没人写成硬门」结论**已被推翻** | **TransHarness 2611.33757**（replay 硬门 Eq.6）、**ASSAY 2612.17171**（编译期「必须在失败轨迹触发、且不得在最相似成功轨迹触发」+ 「成功轨迹上激活 ≤5%」配额） |
| B. 干净触发器 ≠ 组件有效，**修复率才是瓶颈** | **概念已被做过 / 我们的定量实例仍是增量** | **Calibration Is Not Control 2606.21399**（理论+ALFWorld）、**SecondChance 2611.31586**（AppWorld 有 oracle 指导时修复率仍 ~3%）、**ASSAY 2612.17171**（在激活状态做配对检验，并承认收下 6/11 无效编辑） |
| C. 副作用量级与文献 Harm 同量级 | **成立（支撑性观察，不是新颖点）** | Self-Healing Harness 2609.24130（**211/383 = 55%** 的被拒提案「修好了触发它的失败、却打坏了原本能用的用例」）、TransHarness（回归 9.7% vs 救援 13.0%）、2606.11627 的 Harm |

**最重要的一条更新**：`raw_harness_side_effects.md` §6 缺口 1「把成功轨迹上的触发率写成接受硬门并给出统一阈值的工作：没有」——**这条现在是错的**。TransHarness（2026-11-25）与 ASSAY（2026-12-10）两篇前期调研漏掉的论文，都已经把「触发器在成功/失败轨迹上的激活统计」做成了**硬性准入条件**。这是本轮最关键的发现，直接影响主张 A 的表述。

---

## 1. 最接近的已有工作

### 1.1 本轮新发现（前期调研漏掉、且最贴近我们）

#### (1) TransHarness — 2611.33757（v1 2026-11-25，API 显示已到 v3）【已核实全文 v1】
*TransHarness: From Benchmark Overfitting to Transferable Harness Evolution*（HUST / 联通 / 厦大 / 北交）

做了什么：把 harness 的改动写成**干预策略** `u = (s, g, c)` =（harness 位置 s、可执行触发器 g、诊断指导 c），从**同任务的成功–失败对比**（H0 下的 τ⁺/τ⁻ 对）导出；然后用**跨任务回放**筛触发器、用**独立语义评审**筛指导内容，最后组合冻结。

关键数字与公式（全部原文）：
- **回放硬门（Eq.6）**：对策略 u，在**其他来源任务**的 N 条轨迹对上回放触发器，记 `n(u) = (n₋, n₊, n±, N)` = 只在失败执行上激活 / 只在成功执行上激活 / 两者都激活。门为
  `G(n(u)) = 1[ n±/N < 0.9 ] · 1[ n₋ ≥ n₊ ]`。
  原文解释：「rejects nearly indiscriminate event-triggered activation and policies that more often single out successful executions」。**不通过就直接淘汰，进不了语义评审。** 这是与我们的门同构的**硬门**。
- **代价分解**：Eq.2 `Δ_D(u|H) = a_D · v_D`（暴露率 × 条件价值）；Eq.4 `Δ = (1−p₀)·r − p₀·q`（救援率 r、回归率 q）；**Eq.16 `P(Y_H=1, Y_{H+u}=0) ≤ P(A_u, Y_H=1)`**——回归**必须**以「在本来成功的执行上触发」为前提。这条不等式正是我们「损失集中在已解任务」的理论上界，可以直接引用。
- 漏斗实例（Qwen Code）：26 个来源轨迹对 → **11 个候选过回放门** → 8 个再过三道语义检查。
- 消融（DeepSWE v1.1）：完整 76.4（救援 +13.0 / 回归 −9.7）；**w/o learned triggers**（改为「第一个合格事件就投递」）72.6，救援几乎不变（+12.7）但**回归 9.7→13.3**；w/o reassessment（保留触发器、把诊断指导换成规定动作）65.5，救援 8.8、回归 16.5；两者都去掉 66.4、回归 17.7；w/o construction review 67.3。
- 来源预算：25/50 个来源任务时**低于基线**；50 任务版救援更多（14.7）但回归更大（17.1），100 任务版 13.0/9.7——「更强的结果来自更少打坏成功，而不是更多救援」。
- 迁移结果：DeepSWE v1.1 76.4（+3.2）、Terminal-Bench 2.1 95.5（+5.6，DeepSeek Harness 上）。对比 Meta-Harness 69.0（−4.1，+12.7/−16.8）、Self-Harness 73.5（+0.3，+13.3/−13.0）、RRSI 73.5（+0.3，+11.5/−11.2）。

**他们没做的**：没有报告「触发器在成功轨迹上的激活率」这个**数值**本身（只作为门）；没有做「去掉回放门」的消融；没有报告任何「过了门但修复率为 0」的案例；触发器不是正则/ token 型；基准是 coding agent（SWE-bench Pro → DeepSWE / Terminal-Bench），**不是 AppWorld**。

#### (2) ASSAY — 2612.17171（2026-12-10）【已核实全文】
*ASSAY: Testing Harness Edits Where the Agent Fails*

做了什么：把每个候选改动当作「在某个执行状态上干预」的**假设**；用多次运行的前缀树定位「通过与失败分岔的状态」；从该状态**回放前缀**后做配对 ON/OFF 续跑；最后在未见过状态上做序贯检验。

关键数字与判据（全部原文）：
- **编译期硬约束**：「Each edit must compile and, when replayed offline, **must activate on the failing trajectory but not on its closest passing run**; violations are returned to the proposer for up to two revisions.」——这就是「成功侧必须审计」的最直接形式。
- **离线筛选（零模型调用）**：把触发器在已记录轨迹上回放；按「同任务内失败 vs 成功的激活对比」（pairwise logistic loss 的 split gain）与 coverage 排序；原文配额：「top four by [contrast], then top four by [coverage] **among candidates that activate on at most 5% of passing trajectories**, and up to three candidates that act at every step, for which activation counts carry no information.」——**5% 的成功侧激活率上限**，比我们的 10% 更严。
- 筛选在花任何 rollout 之前**砍掉 85–88% 的合法提案**；前缀回放省 35–52% executor token；配对把效应估计方差降到整轨迹比较的 0.07–0.54。
- 序贯准入：held-out 状态上 Dirichlet/McNemar，plan 20、最多延到 120 状态。
- **精度代价（对我们最有用）**：held-out 检验收下 31 个「测试集上显著为正」的编辑中的 27 个，**同时收下 11 个无效编辑中的 6 个**；42 个里没有一个显著为负。原文原话：「The cost is precision」。
- 消融（WebShop / ScienceWorld，27B）：w/o 前缀树随机失败 47.0（−21.7%）/ 80.2；w/o 树且单次运行 15.3（−74.5%）/ 75.4；整轨迹不 replay 50.1；用前后分数 53.4；固定 20 状态 57.0；完整 60.0 / 89.2。
- **AppWorld 上有「空 harness → 演化后」的完整对照**：起始 harness 14.0（27B）/ 40.3（V4.1-Flash）→ ASSAY 78.6 / 83.1；测试集 168 题。
- **AppWorld 的运行噪声基线（我们最该引用的外部数字）**：同一 harness 重跑，AppWorld 上「失败任务第二次变通过」占 28.8%、「通过任务第二次变失败」占 21.5%；**44.2% 的失败轨迹落在「同一 harness 另一次运行就能过」的任务上**（215 条）。这是我们「出现某个错误几乎不携带信息」在 AppWorld 上的直接外部证据。

**他们没做的**：没有把「成功侧激活率」写成带统一阈值的**接受门**（是编译期约束 + 排序配额，不是准入门）；没有报告「失败侧频率选触发器会选出通用 token」这一失效模式；没有报告 lift < 1 的反相关签名；没有报告「过了筛选/检验但任务级修复率 0」的案例（只报了「收下 6/11 无效编辑」）。

> 命名冲突提醒：2606.15390 *Not All Skills Help: Measuring and Repairing Agent Knowledge* 也把自己的框架叫 **ASSAY**（AppWorld + τ-bench，per-skill 随机 masking）。引用时务必写全标题+id，避免审稿人混淆。

#### (3) Self-Healing Harness — 2609.24130（2026-09-21）【已核实全文】
*Self-Healing Harness for Runtime Oversight of Agent Self-Modification*（UIC / Capital One AI Labs）

做了什么：Detect → Notice → Heal → Validate 环；agent 自己写自然语言行为规则，**外部运行时门**决定是否持久化：「acquire persistent cross-episode authority only after **measured improvement on the triggering failure without regression beyond a fixed margin on protected cases**」；有 matched replay 证据，另有 corpus-level guard 重测累积规则集。

关键数字：
- **16 组配对 Baseline/Harness，覆盖 AppWorld、Terminal-Bench、τ²-bench**。
- agent 提出 2,306 条规则，晋升 1,244 条、退役 1,062 条（约 46% 被拒）。
- **在 383 条由 replay 判定的退役中，211 条（55%）"improved their triggering failure while degrading a case that previously worked"**。原文结论：「locally beneficial self-modifications can introduce collateral regressions often enough to materially affect gate decisions」。
- 任务完成分 16/16 组更高，但只有 2 组的配对 bootstrap 区间排除 0。

**他们没做的（对我们有利）**：Detect 是**轨迹级分数触发器**（stall/regression + tier-0/2 指标绝对阈值），不是观测/动作上的正则；全文 **"specificity" 出现 0 次、"false positive" 0 次**——**完全没有触发器特异性度量**，门是纯结果型（触发失败上要有改进 + 保护用例不回归）。也没有报「修好了触发它的失败但仍被拒」之外的成功侧触发统计。

#### (4) SecondChance — 2611.31586（2026-11-23）【已核实全文】
*SecondChance: Benchmarking Reliable Error Recovery in AI Agents*（Georgia Tech AVA Lab）

做了什么：129 个**自然产生**的错误检查点（来自 agent 自己在 τ²-bench / BFCL / **AppWorld** 上的尝试），12 个模型在四种条件下从同一检查点续跑：无帮助 / 错误告知 / 错误位置 / **修复指导**；共 5,760 次续跑。指标含错误纠正、任务成功、策略合规、**环境状态保全**、修复持久性、成本。

关键数字：
- **恢复很稀有**：最好的模型（GPT-6.1-sol）无帮助完成 16%、给修复指导 27%。分环境最好成绩：τ² 34%、BFCL 24%、**AppWorld 11%**。
- 跨模型合计，plan-assisted 完整恢复：τ² 17/455、BFCL 37/444、**AppWorld 18/538（3.3%）**；无帮助分别 8 / 7 / 7。
- **「纠正 ≠ 恢复」**：Llama-3.3-70B 在 τ² 上纠正 26% 但完成 0 次恢复；**AppWorld 上 84 次「成功」的续跑里有 40 次把原错误留在原地**（含重复付款）。
- 57 个「已验证可修」的检查点里，**12 个在任何模型、任何条件下都没被纠正过**；纠正还会丢失（开源模型在 BFCL 上 57 次 plan-assisted 纠正中有 10 次丢失）。

**意义**：这就是「**AppWorld 上注入式指导 vs 无帮助的对照**」，而且是**最强版本**——触发点已知、指导是 oracle 级（已验证的撤销方案）。即便如此，AppWorld 的完整恢复率仍只有 ~3%。我们的「lift 9.82 的触发器修复率 0%」**不是异常值，而是这个分布的低端**。这条既是我们的外部支撑，也**削弱了「干净触发器≠有效」作为新发现的分量**。

#### (5) T2A — 2610.16725（2026-10-12）【已核实全文】
*Trace-to-Architecture: Capability Bottleneck Diagnosis for Harness Revision*

做了什么：开发 agent 用成功+失败任务的执行证据诊断瓶颈、修改 harness 组件，然后做**三类验证**：目标任务是否改善、**被保护的已成功任务是否仍然成功**、**编辑是否真的被触发**。

关键点：
- 接受条件**在验证运行之前登记**（preregistered plan），「Acceptance requires satisfying all conditions of the applicable plan」；判定由开发 agent 做，「the program does not independently adjudicate semantic acceptance」。
- ALFWorld / ScienceWorld / **AppWorld** 上都比最强基线高 6.2–30.3 点；把 T2A 的诊断与验证写进 Meta-Harness 指令，ScienceWorld 均分 +21.6；完整 T2A 52.6±1.9 → 84.6±0.5。
- 案例：某检查使「成功的双物体任务从 17 掉到 7」；R5 配置**未被接受**，因为「两条新阻断规则都没触发，且两个其他家族的受保护任务回归」。
- **注意方向**：它的「edit triggering」条件是**召回侧**（必须真的触发），不是特异性侧（不得过触发）。也没有成功侧触发率统计。

#### (6) Calibration Is Not Control — 2606.21399（v2 2026-06-19）【仅摘要】
- 论点：**同一个失败风险下，不同状态的「干预是否有帮助」可以不同**；严格单调的重标定不改变阈值策略类，因此**无法**恢复这个区分。作者把「监督目标从 failure 换成 intervention utility」后，ALFWorld 上 regret 0.51 → 0.09；在线 300 个未见任务（固定更强模型接管）：接管更少（35% vs 48%）且成功更多（45% vs 37%）。
- 结论句：「Oversight signals should be evaluated by the decisions they support alongside their predictive quality.」
- **这是我们主张 B 的概念版、且理论更干净**。我们的表述必须落在「正则触发器 + AppWorld + 任务级修复率」这个具体实例上，不能声称首次提出「检测≠修复」。

---

### 1.2 点名核查的六篇（数字逐条核对）

| 论文 | 前期调研的说法 | 本轮核对结果 |
|---|---|---|
| **SkillBrowser 2610.23554**【已核实全文】 | UER 100%→70.9%，准确率 93.2%→97.9% | **核对无误**（micro-aggregated over all settings：「reduces UER from 100.0% to 70.9% while improving accuracy from 93.2% to 97.9%」）。补充：分单元 UER 跨度很大（GPT-5.4-mini/LogicBench **5.9%**、Gemini/LogicBench 7.3%，而 GLM-5.1/MedCalc 99.4%）；20 个 model–benchmark 对中 19 个降低 UER（1 个持平）、18 个准确率提升。**关键限定**：原文明确「BER and UER **diagnose** the model's access behavior rather than certify correct self-assessment」，且分区**排除了「两种条件都错」和「被 gold skill 伤害」的实例**。所以 UER 是诊断指标、且分母不含「被注入打坏」的样本——不能直接当门用。 |
| **AgentSpec 2503.18666**【已核实全文】 | 规则 P 95.56% / R 70.96%，code 87.26% | 数字存在但**术语有坑**：Table 6 的列名是 **Enforced (%)**，code 87.26 / embodied 95.56 / AV 62.50。95.56% 是「LLM 生成规则在未见风险场景上成功拦截的比例」，正文称之为 precision；70.96% 是在 SafeAgentBench 提供的**安全对照**上算的，正文称其为 recall。也就是说这两个数**不是「触发器在成功轨迹上的精确率/召回率」**，而是安全拦截率。**引用时必须加这个限定**，否则会被审稿人抓。 |
| **ReInBench / ReCoF 2610.36471**【已核实全文】 | 1403 事件 725 自恢复；OSWorld 54.8%、Web 32.8%；中位 2–3 步；73.3% | **全部核对无误**：1,259 traces / 1,403 error events / 725 self-recover（其中 553 有可观测识别点、172 没有）；OSWorld **659/1202 = 54.8%**、Web **66/201 = 32.8%**；端到端恢复时长中位 **OSWorld 2 步 / Web 3 步**（长尾到 78 / 48 步）；**OSWorld 上 73.3% 有可观测识别的事件在随后 2 步内恢复**；ReCoF Macro-F1 相对 +9.02%。补充：他们把「预测会不会自恢复」当作**是否干预的判据**，正类 = 不自恢复，报 P/R/F1/Macro-F1——**是判据但不是准入门**。 |
| **PRISM 2602.01532**【已核实全文】 | 代价导出阈值；false alarm −22.78%、F1 +20.14% | **核对无误**。阈值有闭式：Bayes 最优门 `intervene ⟺ p_accept ≥ τ(p_need)`，`τ(p_need) = C_FA / (C_FA + p_need·C_FN)`（App. A Prop.1），odds 形式 `p_accept/(1−p_accept) ≥ p_need·C_FN/C_FA`；比较静态：提高误报代价 C_FA 收紧门、提高漏帮代价 C_FN 或需求概率放宽门。**这条公式是我们把「≤10% / lift ≥2」换成代价推导的最直接模板**。 |
| **Rewind-IL 2604.16683**【已核实全文（摘要段）】 | over-trigger + split conformal 标定 | **核对无误**，原句：「Existing runtime monitors either require failure data, **over-trigger under benign feature drift**, or stop at failure detection without providing a recovery mechanism」；检测器 TIDE 用 split conformal prediction 标定。**注意领域是机器人模仿学习（cs.RO）**，不是 LLM agent，引用时要说清是跨领域类比。 |
| **Synapse-Control 2611.13615**【已核实全文】 | 规则 shortlist + 1.7B 分类器决定是否发送；PVT cooldown + token 预算；1308 次尝试 270 成功（+29.8%）、省 4987 次诊断、辅助时间 −50.2%/−51.0% | **全部核对无误**。补充关键细节：分类器是**三分类**（Helpful / Irrelevant / **Harmful**），优先级 `v = P(Helpful) − P(Harmful)`，冻结工作点 0.90；AppWorld 上 **admission precision 94.0%（47/50）、recall 72.31%、coverage 65.79%，76 个候选里放进 1 个 harmful**；WebShop 98.15% / 87.60% / 72.00%。另有确定性「电路闸」触发标志（O(1) 布尔）、AppWorld 判「连续 3 步相同动作–观测」或「同一批已知 GET 接口观测未变」。**这是目前最接近「学习式特异性门」的公开实现**，但它的 precision 是「与 teacher 有用性标签的一致率」，不是「在成功轨迹上的触发率」，也没有报「无注入 vs 注入」的已解任务损失分解。 |

### 1.3 其他值得引用的相邻工作

- **StepShield 2601.22136（v2，2026-01-29）**【已核实全文 v2】：9,429 条 code-agent 轨迹，定义 EIR（早期干预率）。**847 条正则规则的 StaticGuard：recall 86%、在干净轨迹上 FPR 77.8%、EIR 0.23 vs 随机 0.24（p=0.66）、平均比违规起点早 5 步触发（IG=−5.0）、在 8.1% 基础率下 PPV 0.089（91% 是误报）**；LLMJudge 95.4% recall / 5.6% FPR / EIR 0.89。原文结论：「regex guardrails detect syntax, not intent」。并引 PolyGuard：模式类护栏 FPR 30–60%。**这是「正则触发器打在良性内容上」最硬的外部量化**，但领域是安全监控（rogue code agent），且它把问题归到**时机**而不是**接受门**。
- **2601.22352 Recoverability Has a Law (ERR)**【仅摘要】：把可恢复性形式化为 Expected Recovery Regret，并给出与 Efficiency Score 的一阶关系，5 个 tool-use benchmark 上预测误差 ≤0.05。可作为「自恢复不是偶然」的理论引用。
- **2612.08648 Retry, Repeat or Quit**【仅摘要】：15 个 0.36B–8B 模型、96 任务、8,593 episode、6 种「失败如何呈现」的 harness 条件；错误记录会让失败调用更容易复现（≤1.5B），去掉失败调用使重复率降 5.0 点、循环 22.6%→14.9%，但把错误文本换成通用消息使成功率**降 9.6 点**。**这是「注入内容本身（哪怕是错误消息）也有副作用」的干净对照**，且明确是 harness 条件对照。
- **2610.35992 Before the First Edit?**【仅摘要】：审计「政策分配 / 请求资格 / **触发** / 计划投递 / 观测到源码变化」五个事件，指出「guidance 在每次观测到的首次改动之前到达」，但明确声明「这些数据**不**表明 planning 改善修复正确性」。可引作「触发时刻可审计」的先例。
- **2610.02142 Keyword Harnesses Fail Open**【仅摘要】：关键词匹配式 benchmark 会给「从没真正调用工具」的模型记分；两个模型在宽松指标上几乎相同（B4 0.660 vs 0.650），逐字复现检查完全分开（6/6 vs 0/6）；两个模型都 **over-trigger**（负样本上不调用工具的比例只有 0.09 / 0.17）。**关键词/正则式判据的假阳性与假阴性在工具调用评测里已被系统记录**，并主张「should gate tool-use claims」。
- **2612.11599 Beyond Error Detection**【已核实全文】：把升级价值分解为 error opportunity × **条件 Repair 率**（base 错的那些） − (1−e) × **条件 Damage 率**（base 对的那些），并给 Net mass。StableToolBench 上条件 Damage 从 5.9% 升到 14.8% 而 Damage mass 保持 5.5%。30% 强模型 token 预算下 LoTISGate 保留 Always-Escalate 73% 的准确率增益。**这是「Repair/Damage 分解」最成熟的度量词汇**，我们的表可以直接沿用；他们的结论是「高不确定区同时错误更多、也更好修」，与我们的「lift 9.82 但修复 0%」方向相反——正好构成对照。
- **2609.36043 SAGE**【仅摘要】：统计型接受门（逐题配对比较 + 单侧配对检验，不可靠就 abstain），20 个设置中 19 个降低回归率（如 LiveMath 36.5%→0%）。**门的形态可借**。
- **2610.38392 Masked Erosion**【仅摘要】：接受门只看当前模型下的任务成功，会**看不见被冗余保护掩盖的删除**；411 次改进循环 + 10 种门规则；20 题 batch 保住全部保护，40 题 batch 丢光 6 个。**「门看得见什么、看不见什么」本身的先例**，可用来支撑我们「门放在来源失败状态上就看不见已解任务损失」的论证。
- **2610.04575 From Probe Scores to Alarm Policies**【仅摘要】：AUROC 高 ≠ 部署可用；提出 Operational Validity Contract，锁定 5%/10% 检出率，AgentDojo 上 AUROC 0.922 的监控在 5% 工作点**一个正例都没检出**；本想给 10% 误报率的阈值在测试上实际实现 18.7–20.0%；支持不足时选择 abstain 而不是报「机械 0 FPR」。**「阈值必须按目标误报率标定并诚实报告」的规范先例**。
- **2610.02925 PU Learning for False Alarm Auditing**【仅摘要】：把安全监控的误报审计形式化为 PU 排序问题（只有已验证安全的非告警轨迹可用），macro AUPRC 0.6444，5% 复核预算下比 PULDA 多找回 33.3% 误报。**如果我们要把「成功侧触发率」估得更省样本，这是现成工具**。
- **2606.15390 Not All Skills Help (ASSAY)**【仅摘要】：随机 masking 测每个 skill 的因果贡献，技能库存在普遍因果异质性、聚合后抵消；AppWorld hardest split 69.3%（相对 +47.4%）；增益主要来自 **per-task masking（推理时匹配）**，不是全局删坏 skill。**支撑「注入必须按状态/任务条件化」**。
- **GUARD 2611.23476 / AutoRefine 2601.22758 / gepa-guard 2612.27693 / DarwinX 2608.07545 / FGSE 2611.14326 / HarnessLens 2608.27311 / HarnessFix 2606.06324 / Library Drift 2605.19576 / 2606.11627**：【引用前期调研】，本轮未复核。其中 GUARD 明确把「over-triggering：为近期失败写的宽规则打破了本来能做的任务」列为自编辑三大失败模式之一，并给出 `h_max / δ_noise / μ_min` 的具体门参数与「10 个 replay 任务上 hurt=lift=6.25pp 的过宽重写被拒」的案例——**这是我们「过宽触发器代价」最接近的量化先例**。

---

## 2. 它们没有做什么

1. **没有人报告「按失败侧出现率选触发器会选出通用 token」这一失效模式**。【已核实全文 + 检索未果】我检索了 `over-trigger / trigger+harness+gate / false positive+trigger+intervention / generic tokens / regex+harness / success trajectories+trigger / passing runs+audit / activation+successful executions / rescue rate+regression rate / replay+trigger+policy / selectivity+intervention` 等组合，**没有找到**任何工作报告：失败侧 token 频率阈值会选出 `Output`/`error`/`Traceback`/常见 API 名这类**在成功侧同样高频**的通用 token；更没有人报告**反相关签名**（某个"失败签名"在成功轨迹里比失败里更常见，lift < 1）。TransHarness 与 ASSAY 都用「失败 vs 成功的对比」来**构造/筛选**触发器，但都**没有把「只在失败侧选」这个朴素基线当成对照跑一遍**，也没报告它的后果。
2. **没有把「成功侧触发率 + lift」写成带统一数值阈值的接受硬门**。【已核实全文】TransHarness 的 Eq.6 是**硬门**但阈值很松且是配对型（`n±/N < 0.9` 且 `n₋ ≥ n₊`）；ASSAY 的 5% 是**排序配额**（只对第二档候选生效）加**编译期单案例约束**，不是准入阈值。**没有任何一篇给出「成功侧触发率 ≤ X% 且 lift ≥ Y」这种总体率 + 提升比的判据，更没有给 X/Y 的取值**。
3. **没有人做「去掉特异性门」的消融**。【已核实全文】TransHarness 消融了 learned triggers（投递时机）与 reassessment（指导内容），**没有**消融 replay 门本身；ASSAY 消融了前缀树与检验方式，**没有**消融离线筛选。**我们手上其实已经有这个消融的第一手数据**：过宽组件在 dev_sel（+1.49pp）与 22 个来源失败状态（+2.27pp、0 退化）上都过门，在 32 题面板上 −5.47pp、在 10 个已解任务上 −22.5pp——这就是「不设特异性门、只看触发侧」的实际代价。
4. **没有人证明「高特异性触发器仍可能完全无效」**。【已核实全文】ASSAY 最接近（承认收下 6/11 无效编辑、局部检验在 10 个状态后无正效应即停），但它把这当成**精度代价**而不是**结论**；SecondChance 给了 AppWorld 上「oracle 触发点 + oracle 指导也只有 ~3% 完整恢复」的强证据，但它的框架是错误恢复基准，不是触发器审计。**「lift 9.82、修复率 0%」这个具体组合没有被任何工作报告过。**
5. **AppWorld 上「注入式组件 vs 空 harness」的对照：存在，但都不是我们的形态**。【已核实全文】存在的：Synapse-Control（+29.8% vs Base）、ASSAY 2612.17171（14.0→78.6 / 40.3→83.1，且是**同状态配对 ON/OFF**，正是"组件 vs 空 harness"的受控形态）、T2A（AppWorld 上带受保护任务回归检查）、Self-Healing Harness（16 组配对，含 AppWorld）、SecondChance（AppWorld 上「无帮助 vs 错误告知/位置/修复指导」四条件对照）。**不存在的**：（a）**注入一段由正则触发的自然语言 note** 与空 harness 的配对对照；（b）**报告为负结果**的 AppWorld 组件（现有 AppWorld 结果全部为正，或如 Library Drift 的 +0.0pp 是 skill 库而非条件触发组件）；（c）**在 AppWorld 上做「已解任务损失」的显式分解**（ASSAY 有 solved-set 概念但用于演化契约，不用于注入 note 的副作用报告）。
6. **没有人把「触发器审计」做成零成本离线流程并给出可复用的两数判据**。【已核实全文】ASSAY 的离线筛选是零模型调用（这与我们的 `scripts/audit_trigger` 同性质），但它把 85–88% 的淘汰归因于「排序 + 去重 + 配额」，没有把「成功侧触发率 / lift」作为**可对外报告的两个数**。

---

## 3. 我们的主张：新颖 / 增量 / 已被做过

| # | 主张 | 判定 | 理由 |
|---|---|---|---|
| A1 | 「触发器特异性必须是接受硬门」 | **已被做过（强形式）** | TransHarness Eq.6 就是硬门（不通过即淘汰）；ASSAY 有编译期「不得在最相似成功轨迹上触发」+ 5% 成功侧配额；T2A 有 preregistered 全条件接受门（虽是召回侧）。**不能声称首创。** |
| A2 | 「成功侧必须审计、失败侧频率选触发器会失效」 | **新颖（具体失效模式）/ 增量（方法）** | 无人报告通用 token 与 lift<1 反相关签名；无人把「只在失败侧选」当基线跑。方法本身（成功/失败对比导出激活边界）AutoRefine、ASSAY、TransHarness 都用。 |
| A3 | 「两数硬门：成功侧 ≤10% 且 lift ≥2」 | **增量（更严的实例化，无外部阈值可对齐）** | 形式比 TransHarness（0.9 / n₋≥n₊）与 ASSAY（5% 配额）更严且是总体率+提升比；但**没有任何外部工作给出可对齐的 X/Y**，我们的取值目前是自定的，需要用 PRISM 式代价推导或 2607.12338 的面板规模口径来论证。 |
| B1 | 「干净触发器 ≠ 组件有效」 | **概念已被做过 / 我们的实例是增量** | Calibration-Is-Not-Control 给了理论与 ALFWorld 证据；SecondChance 给了 AppWorld 上 oracle 条件也只有 3% 恢复；ASSAY 在激活状态做配对检验。**不能声称首次发现「检测≠修复」。** |
| B2 | 「lift 9.82 的触发器修复率 0%」 | **新颖（具体证据）** | 无任何工作报告「高特异性触发器 + 零任务级修复」；SecondChance 的 3.3% 是跨模型合计的**上界侧**参照，说明我们处在分布低端而非异常。 |
| B3 | 「修复率才是瓶颈，应作为第二道门」 | **增量** | ASSAY 的局部配对检验、TransHarness 的 rescue/regression、SAGE 的配对检验都已在做「效应侧的门」；**「把修复率写进接受门并给最小值」这一步没人做**，但它是一个自然推论，容易被审稿人视为 obvious。 |
| C | 「副作用量级与文献 Harm 同量级」 | **成立，非新颖点** | Self-Healing Harness 55%（211/383）、TransHarness 回归 9.7% vs 救援 13.0%、2606.11627 的 Harm 15.7%/35.7–41.2%。**只能作为「我们的 −22.5pp 不离谱」的定位说明。** |
| D | 「两道门都过了、面板仍 −5.47pp」 | **新颖（负面结果 + 门放置论）** | 无人报告「门只看触发它的失败状态 ⇒ 看不见已解任务损失」这一具体失败；Masked Erosion 是最接近的「门看不见什么」先例但机制不同（冗余保护被掩盖）。**这是我们最稳的差异化点。** |

---

## 4. 差异化定位建议

**核心叙事建议改成**（把重心从「我们发明了特异性门」挪到「我们测出了不设门/设错门的代价，并给出可复算的两数判据」）：

1. **主 claim 换成「门放在哪」而不是「门要不要」**。TransHarness / ASSAY 已经证明「要」。我们独有的是：**把门放在「触发它的失败状态」上是盲的**——dev_sel +1.49pp、22 个来源失败状态 +2.27pp（0 退化）都过，32 题面板 −5.47pp、10 个已解任务 −22.5pp。这与 Self-Healing Harness 形成漂亮对照：他们的门**含受保护用例**，所以 55% 的「修好触发失败但打坏别处」被拦下；我们的两道门**不含**，所以没拦下。**「门的三个位置（触发侧 / 总体 / 已解集）各自能看见什么」是一个可做的、干净的贡献。** 引用 Masked Erosion 作为「门看得见什么」的问题意识先例。
2. **把「失败侧频率选触发器」当成显式基线**。这是最便宜、最可复现、也最不容易被抢的一击：证明朴素判据会选出通用 token，并且会出现 lift 0.84 的反相关签名。**没有任何工作报告过这个对照**（TransHarness/ASSAY/AutoRefine 都直接用成功-失败对比，从不跑朴素基线）。形式上写成一个 2×2：{失败侧频率选 / 成功-失败对比选} × {有门 / 无门}，我们已经有三格的数据。
3. **两数判据 + 代价推导**。保留 `成功侧触发率 ≤ 10% 且 lift ≥ 2` 作为**实例**，但用 PRISM 的 `τ = C_FA/(C_FA + p_need·C_FN)` 把 10% 与 2 换成「漏帮/误报代价比」的函数，并明确写出我们在 32 题面板上的代价比（面板上单题 3.1pp）。同时借 2607.12338 与 ASSAY 的 AppWorld 噪声基线（28.8%/21.5% 翻转、44.2% 失败落在可过任务上）**先论证 32 题单 seed 面板不够**，改用 avg@k（k≥3）——否则 −5.47pp 只相当于 1.75 题，会被直接质疑。
4. **修复率作为第二道门 + 用外部基线标定**。用 SecondChance 的 AppWorld 数字（oracle 触发点 + oracle 指导：合计 18/538 = 3.3%，最好模型 11%）作为「可达到的修复率」的外部参照，把「修复率 0%」定位成「处在公开基线的低端」，并把结论写成 **瓶颈在指导内容而不是触发器**——这与 ASSAY 的消融（w/o reassessment 65.5 vs 76.4）和 TransHarness 的消融（w/o reassessment −10.9）完全一致，形成三方互证。
5. **度量词汇直接沿用 2612.11599 的 Repair/Damage/Net mass 与 TransHarness 的 Eq.4/16**。好处：审稿人一眼能对上，且 Eq.16 `P(回归) ≤ P(在本来成功的执行上触发)` 给了我们「21–33 次触发 / 32 任务 ⇒ 10 个已解任务掉 22.5pp」的理论一致性检查。
6. **AppWorld 上的负结果要主动写成负结果**。现有 AppWorld 组件结果全是正的（Synapse-Control +29.8%、ASSAY 14.0→78.6、T2A、Self-Healing Harness 16/16 更高）。**「一个通过两道内部门、lift 达标、但净负的组件」是稀缺的公开负结果**，且与 Library Drift 的「LLM 自写 skill +0.0pp」同类。配上前述 AppWorld 噪声基线与 avg@k，这个负结果的价值会显著高于它的尴尬。
7. **引用纪律**：AgentSpec 的 95.56%/70.96% 必须带「Enforced (%) / 安全对照上的 recall」限定；SkillBrowser 的 UER 必须带「诊断指标、分母排除被 gold skill 伤害的实例」限定；Rewind-IL 必须标明是机器人 IL；两个 ASSAY 必须写全标题+id。

---

## 5. 信息缺口

1. **非 arXiv 渠道完全未检索**：NeurIPS/ICML/ICLR/ACL 2026 正式 proceedings、OpenReview、workshop。本轮 12 篇关键论文全是 arXiv 预印本，其中 TransHarness、ASSAY、SecondChance 都是 2026-11/12 的新稿——**同行评审版本可能还有更早的同期工作**。这是最大的缺口。
2. **2025 及更早的经典文献未系统检索**（前期调研已记此缺口，本轮未补）：指令数增加导致遵循率退化、prompt sensitivity、guardrail 误报率的早期量化。
3. **「反相关失败签名」在更广 ML 文献里的先例未查**：标签噪声下的失败预测、spurious/anti-correlated feature、Clever Hans、subgroup shift 下的 risk score 失效。我们的 `Execution successful` lift 0.84 很可能落在这条线上，若有人已经形式化过，会削弱 A2 的理论分量（但不影响我们的实测）。
4. **未核实是否有工作做过「去掉特异性门」的消融**：只确认了 TransHarness 与 ASSAY 没做；其他 harness-evolution 论文（Meta-Harness、SkillOpt、RRSI、Self-Harness、GEPA 系）的附录消融没有逐篇查。
5. **未检索「把修复率/效应量写成接受门最小值」的工作**：只找到 SAGE（配对检验 + abstain）与 ASSAY（后验概率阈值），没有找到「最小修复率」形式的门。
6. **AppWorld 上条件触发 note（区别于 skill 正文 / 记忆 / 系统提示）的公开负结果清单**：仍为空。最接近的是 Library Drift 的 +0.0pp（LLM 自写 skill）与 GEPA-Curator 的「失败信号可能有害」，都不是条件触发 note。
7. **本轮未复核前期调研中的 GUARD / AutoRefine / gepa-guard / DarwinX / FGSE / HarnessLens / HarnessFix / Library Drift / 2606.11627 的具体数字**（按任务范围只在需要处引用，标注为【引用前期调研】）。若这些数字要写进论文，需再核一遍全文。
8. **我们自己的两处内部缺口**（不是文献缺口，但影响可发表性）：(a) −22.5pp 的归因分类（能力退化 / 输出契约破坏 / 提前 commit 答案）未做；(b) 32 题面板是单 seed，AppWorld 外部噪声基线（ASSAY：重跑翻转 21.5–28.8%）意味着必须补 avg@k 才能站住。

---

## 6. 三条主张各自的风险与最安全的表述

### 主张 A：触发器特异性必须是接受硬门
- **风险：高**。TransHarness（Eq.6 回放硬门）与 ASSAY（编译期「不得在最相似成功轨迹触发」+ 5% 成功侧配额）已经做了；前期调研「没人写成硬门」的结论已失效。若按原表述投稿，会被直接判为「已被做过」。
- **最安全的表述**：
  > 我们不主张「特异性应当成为门」这一原则（TransHarness、ASSAY 已各自给出硬性回放判据）。我们的贡献是三点：(i) 给出**总体率 + 提升比**形式的两数判据（成功侧触发率 ≤10%、lift ≥2），比已知的配对型门（`n±/N<0.9 且 n₋≥n₊`）与单案例约束更严，且可零成本离线复算；(ii) 报告一个**未被任何工作记录的失效模式**——按失败侧出现率选触发器会选出在成功侧同样高频的通用 token，并出现 lift<1 的反相关签名（`Execution successful`：成功侧 11.94% vs 失败侧 9.99%，lift 0.84）；(iii) 给出**不设该门的实测代价**：一个在 dev_sel（+1.49pp）与 22 个来源失败状态（+2.27pp、0 退化）都通过的组件，在 32 题面板上 −5.47pp、在 10 个已解任务上 −22.5pp。
- **必须补的一件事**：把 10% 与 2 用 PRISM 式代价推导或面板分辨率论证，否则是自定阈值。

### 主张 B：干净触发器 ≠ 组件有效，修复率才是瓶颈
- **风险：中高**。Calibration-Is-Not-Control 给了更一般的理论版本；SecondChance 在 AppWorld 上给了「oracle 触发 + oracle 指导仍只有 3.3% 完整恢复」的强证据；ASSAY 已在激活状态做配对检验并承认精度代价。「检测≠修复」作为**思想**已不新。
- **最安全的表述**：
  > 我们不主张首次提出「检测不等于修复」（见 2606.21399 的干预价值形式化与 2611.31586 在 AppWorld 上的恢复率基线）。我们报告的是一个**具体、可复算的实例**：一个 recurrence 触发器（成功侧触发率 0.56%、lift 9.82）通过了我们的两数门，但任务级修复率为 0。结合 SecondChance 在 AppWorld 上「已知错误点 + 已验证撤销方案」仍只有 18/538 完整恢复，我们把结论限定为：**在 AppWorld 上，触发器特异性是必要条件但远非充分条件，瓶颈在注入内容（诊断指导）而非触发时刻**——这与 ASSAY（w/o reassessment 65.5 vs 76.4）和 TransHarness（w/o reassessment −10.9）的消融方向一致。
- **不要写**：「我们发现高特异性触发器无效」这种无基线的绝对表述；**要写**：「在 X 个候选触发器中，通过门的 Y 个里任务级修复率为 0，而同期外部基线为 3–11%」。

### 主张 C：副作用量级与文献 Harm 同量级
- **风险：低**（它本来就不是新颖点）。但**不要**把 −22.5pp 直接和 2606.11627 的 41.2%/35.7% 并列成「同量级」而不加限定：那篇注入的是**训练期见过的特权上下文**，我们注入的是**没见过的 note**，分母与口径都不同。
- **最安全的表述**：
  > 我们的已解任务损失（10 个任务上 −22.5pp，33%→11%）与三类外部量级一致：Self-Healing Harness 报告 383 条被拒提案中 211 条（55%）"improved their triggering failure while degrading a case that previously worked"；TransHarness 报告救援 +13.0 / 回归 −9.7，并把触发时机换成「第一个合格事件」后回归升到 13.3；2606.11627 的 `Harm = P(带上下文时错 | 无上下文时对)` 在 system-prompt QA 上最高 15.7%、在 text games 上 35.7–41.2%（口径不同：它注入的是训练期见过的特权上下文）。此外 TransHarness 的 Eq.16 给出 `P(回归) ≤ P(在本来成功的执行上触发)`，与我们「触发 21–33 次/32 任务、损失集中在 10 个已解任务」在量级上自洽。
- **必须加的限定**：32 题面板单题 = 3.1pp，−5.47pp ≈ 1.75 题；ASSAY 在 AppWorld 上测得同一 harness 重跑会翻转 21.5–28.8% 的结果、44.2% 的失败轨迹落在另一次运行能过的任务上。**在补 avg@k（k≥3）之前，不要把 −5.47pp 当成稳健结论**。

---

## 附：本轮核实的 arXiv 条目

| id | 名称 | 本轮用途 | 核实级别 |
|---|---|---|---|
| 2611.33757 | TransHarness: From Benchmark Overfitting to Transferable Harness Evolution | 回放硬门 Eq.6、Eq.4/16、消融 | 全文 v1 |
| 2612.17171 | ASSAY: Testing Harness Edits Where the Agent Fails | 编译期约束、5% 配额、AppWorld 噪声基线、精度代价 | 全文 |
| 2609.24130 | Self-Healing Harness for Runtime Oversight of Agent Self-Modification | 211/383=55%、2306/1244/1062、AppWorld | 全文 |
| 2611.31586 | SecondChance: Benchmarking Reliable Error Recovery in AI Agents | AppWorld 18/538、16%/27%、40/84 | 全文 |
| 2610.16725 | Trace-to-Architecture (T2A) | preregistered 三条件接受门、AppWorld | 全文 |
| 2601.22136 | StepShield: When, Not Whether to Intervene on Rogue Agents | 847 规则、FPR 77.8%、EIR 0.23 vs 0.24 | 全文 v2 |
| 2612.11599 | Beyond Error Detection: Uncertainty Reveals Repairability | Repair/Damage/Net mass 分解 | 全文 |
| 2610.23554 | SkillBrowser: Selective Skill Exposure | UER 100.0→70.9、93.2→97.9、诊断指标限定 | 全文 |
| 2503.18666 | AgentSpec: Runtime Enforcement for LLM Agents | Enforced(%) 95.56/87.26、recall 70.96 的术语坑 | 全文 |
| 2610.36471 | When to Intervene? Errors and Self-Recovery (ReInBench/ReCoF) | 1403/725、54.8%/32.8%、中位 2/3 步、73.3% | 全文 |
| 2602.01532 | PRISM: Festina Lente Proactivity | 代价阈值闭式、−22.78%/+20.14% | 全文 |
| 2604.16683 | Rewind-IL: Online Failure Detection and State Respawning | over-trigger 原文句、conformal | 全文（摘要段） |
| 2611.13615 | Synapse-Control | 三分类器、94.0%/98.15% 精度、270/1308、4987 | 全文 |
| 2606.21399 | Calibration Is Not Control: Intervention Value for LLM-Agent Oversight | regret 0.51→0.09、35% vs 48% / 45% vs 37% | 仅摘要 |
| 2606.15390 | Not All Skills Help: Measuring and Repairing Agent Knowledge（另一个 ASSAY） | AppWorld 69.3%、per-task masking | 仅摘要 |
| 2609.36043 | SAGE: A Statistical Acceptance Gate for Self-Evolving Agents | 配对门、36.5%→0% | 仅摘要 |
| 2610.38392 | Masked Erosion: How Acceptance Gates Lose Redundant Safeguards | 门看不见什么、20 vs 40 batch | 仅摘要 |
| 2610.04575 | From Probe Scores to Alarm Policies | 5%/10% 锁定工作点、18.7–20.0% 实际误报 | 仅摘要 |
| 2610.02925 | Positive-Unlabeled Learning for Agent Safety False Alarm Auditing | 误报审计 PU 排序 | 仅摘要 |
| 2612.08648 | Retry, Repeat or Quit: What Small Local Agents Do After a Tool Call Fails | harness 条件对照、−9.6 点 | 仅摘要 |
| 2610.35992 | Before the First Edit? Measuring When Coding-Agent Guidance Actually Arrives | 触发时刻可审计 | 仅摘要 |
| 2610.02142 | Keyword Harnesses Fail Open | 关键词判据假阳/假阴、over-trigger 0.09/0.17 | 仅摘要 |
| 2601.22352 | Recoverability Has a Law: The ERR Measure | 可恢复性理论 | 仅摘要 |
| 2606.11627 | When Context Returns (Harm / NCA) | Harm 15.7% / 35.7–41.2%（数字引自前期调研） | 摘要 + 前期调研 |
