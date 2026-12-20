# raw_harness_side_effects：注入式 harness 组件的副作用、特异性与 no-harm 门（文献调研）

> 调研日期 2026-12-21，只读；来源为 arXiv API（export.arxiv.org）+ arXiv HTML 全文。
> 触发问题：RecoveryHook 组件在来源失败状态 +2.27pp、dev_sel 84 题 +1.49pp，
> 但 32 题面板 −5.47pp，且损失集中在"学生本来就能解"的 10 个任务（约 −22.5pp），触发 21–33 次/32 任务。
> 标注约定：【实测】= 论文里明确报了数字；【推断】= 我的判断。

---

## 0. 一句话结论

外部文献对我们这个现象的三个要素**都有量化先例**，但**没有一篇给出可直接照抄的触发率阈值**：
(1) 注入内容打坏已解样本是可复现的、量级 5–50pp（§1）；
(2) "触发器精度 / 在已解样本上的触发率"作为**诊断指标**已有成熟定义，但没人把它写成接受硬门（§2）；
(3) retention / no-regression 写进晋升规则已有 5 个以上具体实现，阈值形式可直接借（§3）。

---

## 1. 注入式提示/规则对"本来正确的轨迹"的干扰

### 1.1 最贴近的量化：Harm = P(有注入时错 | 无注入时对)

【实测】**2606.11627** *When Context Returns: Toward Robust Internalization in On-Policy Distillation*
定义 `Harm = P(q_{x,c} 错 | q_x 对)`，即"上下文把本来对的翻成错的"的条件概率。
- 标准 OPD 下 8/8 个 system-prompt QA 设置都有非零 Harm；最严重 Llama-3.2-3B / MedMCQA：**Harm 15.7%**，带上下文准确率比无上下文低 **9.5 点**；Qwen3-8B / Safety 也有 5.5%。
- Text Games（特权上下文是"最优走法提示"）更严重：self-distilled FrozenLake **41.2%**、cross-model Sokoban **35.7%**（NCA 正则后降到 2.4%）。
- 14 个配置上 NCA 平均降 Harm **7.2pp**。
- 【推断】这是"注入内容 → 已解样本翻错"最干净的可引用指标定义；我们的 −22.5pp（10 个已解任务）落在它的 Text Games 区间内。注意差别：它注入的是**训练期见过的**特权上下文，我们是**没见过的** note，因此不能直接比数值，但指标形式（Harm / BothCorrect）可以直接搬。

### 1.2 记忆/技能注入在"已解任务"上的损失

【实测】**2605.12978** *Useful Memories Become Faulty When Continuously Updated by LLMs*
持续 consolidate 的记忆库，utility 先升后降，**可低于 no-memory 基线**；即使从 ground-truth 解里 consolidate，GPT-5.4 在 ARC-AGI 上对**此前无记忆能解**的题有 **54% 失败**。回归来自 consolidate 步骤而非经验本身；episodic-only 对照仍与各 consolidator 持平。

【实测】**2610.23554** *SkillBrowser: Selective Skill Exposure*
把实例按结果分成 skill-beneficial（无 skill 错、有 gold skill 对）与 **skill-unnecessary（两种情况都对，即"本来就能解"）**，并定义暴露率 BER / UER。
静态检索在 skill-unnecessary 实例上 **UER = 100%、准确率 93.2%**；Meta-Skill 管理后 **UER 70.9%、准确率 97.9%**（20 个 model–benchmark 对中 18 个提升）。
原文结论直接可引：*"even retrieved procedural contents can disturb otherwise correct reasoning when introduced unconditionally"*。

【实测】**2606.15390** *Not All Skills Help (ASSAY)*
用随机 masking 测每个 skill 的因果贡献，发现 skill 库存在**普遍因果异质性**：同一个 skill 在某些任务类型上有帮助、在另一些上有害，** opposing effects 在聚合后相互抵消，全局 curation 看不见**。AppWorld hardest split 69.3%（相对 +47.4%）；消融显示主要增益来自 **per-task masking（推理时把 skill 匹配到任务）**，不是全局删坏 skill。

【实测】**2605.19576** *Library Drift*
SkillsBench 上 **LLM 自写 skill +0.0pp，人工 curated +16.2pp**；两个可复现触发器：关掉注入（flat floor，+0.002）、过早退役（−0.019）。并指出显式去重过滤器的 **false positive 丢掉的可用 skill 比它防住的重复更多**。

### 1.3 提示规则本身的稀释效应

【实测】**2603.13351** *Prompt Complexity Dilutes Structured Reasoning*
STAR 推理框架单独用 **100%**（n=100 复核），放进 60+ 行生产 system prompt 后降到 **0% / 30%**（各 20 trials）。机制：其他指令（"Lead with specifics"）强迫"先结论后理由"，反转了 STAR 依赖的顺序；有一例模型先输出 "Short answer: Walk." 再用 STAR 推出正确约束——**推理能力没丢，但答案已经先被承诺了**。

【实测】**2607.19257** *Prompt Design at Scale (VeyraBench)*
规则数 N 从 10 增到 160：perfect-response rate 在 **N=80 时对所有模型/格式/位置全部塌到 0**（960 calls/model × 5 模型）。

【实测】**2610.13287** *Do Prompt Optimizers Break Requirements They Are Not Scored On?*（预注册）
GEPA / MIPROv2 / TextGrad 全部产生 regression；HotpotQA 上 citation validity **净退化 10.7–41.6 点，同时 EM 涨 21–34 点**。
**重要的事后分解**：退化主因是输出契约被破坏（200 token cap 下 13.9–47.0% 响应在给出答案前截断）；1024 cap 下抽取失败消失、**内容退化 < 1 点**。
【推断】对我们的直接教训：先给 −22.5pp 做**归因分类**（能力退化 vs 输出/格式契约破坏 vs 提前 commit 答案），三类修法完全不同；这一条几乎零成本。

### 1.4 引导(hint)带来的因果偏差

【实测】**2612.21469** *HintTrees: Counterfactual Credit Assignment for Self-Guided Agent RL*
"引导后成功"把 **hint 的效果**与 **agent 自己恢复的概率**混在一起；奖励被引导的成功会让策略偏向"本来就做得好的状态"。做法：每个 hint 都配一条**同状态的无引导续写**作为对照。
【推断】我们的机制门（只看组件来源的 22 个失败状态）有同构偏差：+2.27pp 里可能有一部分是"这些状态本来也会自恢复"。

---

## 2. 触发器/规则特异性的量化判据

| 工作 | 判据形式 | 关键数字 |
|---|---|---|
| 【实测】**2610.23554** SkillBrowser | outcome-conditioned 分区上的 **UER**（本来就能解的实例中收到注入内容的比例）、BER | UER 100%→70.9%，对应准确率 93.2%→97.9% |
| 【实测】**2503.18666** AgentSpec | LLM 生成的运行时规则（trigger + predicate + enforcement）的 **precision / recall** | embodied：P 95.56% / R 70.96%；code 风险识别 87.26% |
| 【实测】**2610.36471** ReInBench / ReCoF | 把"预测该错误会不会自恢复"作为是否干预的判据；正类 = 不自恢复，报 P/R/F1/Macro-F1 | 1403 个 error event 中 **725 个自恢复**（OSWorld **54.8%**、Web 32.8%），中位 **2–3 步**内；73.3% 有可观测识别的错误在随后 2 步内恢复；ReCoF Macro-F1 相对 +9.02% |
| 【实测】**2602.01532** PRISM | cost-sensitive selective intervention：阈值由"漏帮 vs 误报"的**不对称代价**导出，只在标定接受概率超阈值时干预 | ProactiveBench：false alarm −22.78%，F1 +20.14% |
| 【实测】**2604.16683** Rewind-IL | 指出既有 runtime monitor "在良性特征漂移下 over-trigger"，用 split conformal prediction 标定检测阈值 | 定性 + 标定方法 |
| 【实测】**2611.13615** Synapse-Control | 规则只做 shortlist，由 **1.7B 分类器**（teacher 标注的 state–suggestion 对）决定**是否发送**建议；Prompt Value Table 做 cooldown + token 预算 | AppWorld/WebShop 各 1308 次尝试：270 成功（比 Base +29.8%），省掉 4987 次生成式诊断，辅助控制时间 −50.2% / −51.0% |
| 【实测】**2609.24532** Persona Drift | monitor 与 intervention 分离；比较 static vs adaptive 时机、reinjection vs reflective reminder vs behavior-specific 指令 | 相对无干预漂移率：reinjection −35~38%、reflective −22~27%、**behavior-specific −87%**；但**自适应时机并不优于静态时机**——monitor 的价值在"改什么"不在"何时改" |

【推断】两点可直接用：
1. ReInBench 的 54.8% 自恢复率给出"通用 error token 触发"的**假阳性上界**：即使 pattern 只在真错误上命中，也约有一半事件本来不需要干预。我们 pattern 用的是 `Output`/`error`/`Traceback`/常见 API 名，命中的是"观测文本"而非"错误事件"，假阳性只会更高。
2. 我们现有的 `fire_rate_success ≤ 0.10 且 lift ≥ 2.0` 比文献里最接近的 UER 判据**更严**（SkillBrowser 把 UER 70.9% 也算改进），但缺 PRISM 式的**代价推导**（漏帮 vs 误报的换算）。

---

## 3. 接受/晋升门里包含 retention / no-harm 的先例（含具体阈值形式）

### 3.1 GUARD —— 计数 + 净增益 vs 退化量（最完整）
【实测】**2611.23476** *GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance*
- 明确把 **"local overfitting (over-triggering)：为近期失败写的宽规则打破了本来能做的任务"** 列为自编辑的三大失败模式之一（另两个是 catastrophic forgetting、memory pollution）。
- Soft-HURT 门：hurt set `Q^- = {q : S_q(W~) − S_q(W) < −δ_noise}`，`Hurt = (1/|Q_g|) Σ_{q∈Q^-} (S_q(W) − S_q(W~))`；
  晋升需同时满足 `|Q^-| ≤ h_max`、`|Q^+| ≥ 1[|Q^-|>0]`、`mean gain > max(Hurt, μ_min·1[|Q^-|>0])`。
- **实际参数**：单任务噪声底 `δ_noise = 15` 分（0–100，全 suite 不调）；默认 `h_max = 1` 个退化任务、`μ_min = 1.5` 分；professional suites `h_max = round(0.18|Q_g|)`、`μ_min = 3.0` 且至少 2 个受益任务；保守模式 `h_max = 0` + 允许一次 in-round `[iff]` 修复（`h_rep ∈ {1,2,3}`，修复后按 `h_max=1, μ_min=0` 重过门）。
- 结果：19/19 次执行门晋升全部非退化，post-block forgetting 为 0，部署 token −54%。
- 具体拒绝案例：10 个 replay 任务上 `hurt = lift = 6.25pp` 的 over-broad 重写被拒，避免了 RRSI / Hermes+ 的 **−20.00pp / −13.34pp** 崩塌。

### 3.2 AutoRefine —— 逐用例零容忍 + 保全集优先
【实测】**2601.22758** *AutoRefine: Compiling Trajectories into Validated Typed Agent Artifacts*
`Admit = Contract ∧ Σ_{x∈C} d(x) > 0 ∧ ∧_{x∈P} [d(x) ≥ 0]`，其中 `d(x) = y_R'(x) − y_R(x)`；
C = **修正集**（与来源失败相连），P = **保全集**（来自对比成功的邻近用例 + **负边界用例：要求不得改变已正确行为**）。
修正打平、契约不合规、**任何**保全集退化都拒绝；**保全优先于修正**。作者明说保证是"evidence-bounded"的。
消融：去掉 boundary closure **−15.00pp**、去掉 replay 门 **−16.11pp**（所有构造/准入策略里最大的两项）。
纵向：60 个学习任务后 held-out 89–91%，**此前已解任务无净损失**。

### 3.3 gepa-guard —— 具名检查 + protected floor（硬否决）
【实测】**2612.27693** *Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI*
保留 GEPA 的标量目标，但否决任何"种子 prompt 通过的具名检查"被候选破坏的提案；两层：minibatch 否决 + **固定 protected floor**（搜索前测一次种子通过的 (x,k) 集合，准入前重测，命中第一个退化即停）；不可验证提案 fail-closed。
5 个种子里 4 个未加 guard 的聚合准确率提升，但**全部丢掉 59 个 protected case 中的 3–17 个（5–29%）**；guard 覆盖了 GEPA 自身 **41–47%** 的接受（每 seed 46–104 次）。

### 3.4 DarwinX —— 有界退化预算 + 已解集合复测
【实测】**2608.07545** *DarwinX: Evolving Agent Harnesses Through Natural Selection*
preserve-and-extend 契约：`g(c) = Σ_t Δ_t > 0` 且 **有界退化 `R(c) = Σ_t (−Δ_t)_+ ≤ δ`**；
按 solved set 分类：improver `S(c) ⊋ S(p)`、neutral 保留全部已解 → 可继承；give-one-up 不可继承。
晋升后还要在**该 lineage 已知已解集合**上做 preservation probe 重新采样；screening avg@3、confirm avg@5。

### 3.5 其他
- 【实测】**2611.14326** *FGSE*：每条候选 lesson 写成"precondition + behavior change + expected effect + verifier"的假设，先在临时态试用，再跑 **target-transfer / falsification / archived-regression** 三类探针；falsification 失败 5.0%、**regression damage 1.3%**、有害提交 3.6%，AppWorld 78.8。
- 【实测】**2608.27311** *HarnessLens*：明确批评"在固定任务集上给每个候选打分，会让**聚合分掩盖具体退化**"，改为只在行为相关任务上验证 + attributable-evidence gate；held-out 平均 +7.6–13.6%，预算更省。
- 【实测】**2606.06324** *HarnessFix*：失败归因到具体 step 与 harness artifact → scoped repair operator，patch 走 regression-aware validation；+6.3–18.4%。
- 【实测】**2606.03087** *Learning to Solve, Forgetting to Retain (RLVR)*：把 retention 提为与 acquisition 并列的显式优化目标；"repair-window principle"（恢复成本随复盘延迟急剧上升）。
- 【实测】**2607.07436** *The Blind Curator*：skill 退役是"让库不掉到 no-skill 基线以下"的结构性约束；judge 的 false-pass 率超过阈值（该文为 0.45）会**静默关掉**退役机制，且不出现在任何聚合指标里。

【推断】我们的 retention 门（配对 CI 下界 > −2pp）在形式上比上述都**宽松**：GUARD 限"退化任务数 ≤ h_max 且净增益 > 退化量"，AutoRefine 是逐用例 0 容忍。
32 题面板上单题 = 3.1pp，−2pp 的 CI 下界在 10 个已解任务上基本检不出问题（要 −22.5pp 才会被看到）。

---

## 4. 把失败签名转成窄触发条件的做法

- 【实测】**2611.23476** GUARD：playbook 里的专门例外必须带显式 **`[iff <condition>]` 前置条件**；ContrastEvolve 会把最差候选的"过宽触发器"改写成严格 `[iff]` guard；in-round `[iff]` scope-guard repair 在 `1 ≤ |Q^-| ≤ h_rep` 时触发一次并重新过门。
- 【实测】**2601.22758** AutoRefine：**用失败 vs 成功轨迹对比**导出 type-neutral 的干预规格（明确它观测什么、拥有哪些状态变量、依赖哪些决策、完成条件是什么），再编译成 Rule / Skill / Subagent 中"第一个闭合边界"的那个；保全集里专门放**负边界用例**。
- 【实测】**2611.14326** FGSE：precondition 是候选假设的显式字段，缺了就不构成可检验对象。
- 【实测】**2610.19386** *STRATA*：用 **contrast edges 标记"表面相似但方向相反"的经验**，修复灾难性负迁移（ScienceWorld 78.7 → 96.7，同系统内）；注入行数比最耗上下文的基线少 44%；AppWorld / WebArena / ALFWorld / ScienceWorld 上平均最好、延迟最低、步数最少。
- 【实测】**2611.13615** Synapse-Control：micro-contracts 只编码**接口检查**（必填参数、合法取值），不规定完整任务程序；规则 shortlist + 分类器决定是否发送。
- 【实测】**2606.06324** HarnessFix：批评现有方法"产出 broad / indirect / poorly scoped 的改动"，改为失败→artifact 归因→scoped repair operator。
- 【实测】**2609.18304** *Rollback-Induced Reflection*：可靠恢复应**同时**消除失败条件并保留经验（回滚世界、保留反思），而不是二选一。
- 【推断】对我们最直接可抄的是 GUARD 的 `[iff <precondition>]` + AutoRefine 的"失败/成功对比导出激活边界 + 负边界用例"，替换当前"失败观测里出现率 ≥60% 的 token"这一判据（后者从不检查成功侧，本质是 §1.3 的"竞争指令"风险 + §2 的假阳性）。

---

## 5. AppWorld 上 harness / prompt 组件的已知负结果

- 【实测】**2606.15390** ASSAY：AppWorld 上 skill 的因果效应在任务类型之间异质、聚合抵消；瓶颈是**推理时把 skill 匹配到任务**，不是全局删坏 skill。
- 【实测】**2610.37651** *GEPA-Curator*：在 GoBrowse / ALFWorld / **AppWorld** / τ-bench 上指出 agentic 失败可能来自 prompt 弱点、**harness 限制、随机执行或噪声 judge**，"可能不提供有用学习信号，**甚至有害**"，因此要 curate 哪些任务喂给 prompt optimizer；相对 GEPA 最高 +20.7%、相对 ACE +21.2%。
- 【实测】**2605.19576** Library Drift：LLM 自写 skill +0.0pp；"单次误导注入会通过下游 tool call 与规划决策**复合放大**"（与我们"每个任务都触发"的机制一致）。
- 【实测】**2612.12902** *When Solver Progress Outruns Selection*：AppWorld 上自演化出现 verification plateau，oracle coverage 上升而 realized accuracy 落后，**10 轮内差距从 8.7 扩到 23.8 点**。
- 【实测】**2606.09863**：AppWorld 1879 条轨迹中，self-assessing coding agent 的失败里 **75.8% 是 false success**（声称完成但环境状态没变）。
- 【实测】**2609.08832**：AppWorld 上 GPT-4.1 ReAct **五次全对的任务只有 53%**，而单次 pass 率 77%（consistency gap 24 点）。
- 【实测】**2607.12338** *How Many Tasks Are Enough?*：用 AppWorld / SWE-bench / tau-bench 公开 task-level 记录做 replay，在 5pp 预算网格、0pp 严格阈值下要保持成对结论，**AppWorld 需 15% 任务**、tau-bench 25%、SWE-bench Verified 90%。
- 【实测】**2607.03691** *Don't Blame the LLM*：固定模型、只换 harness（Qwen Code CLI 35 个连续版本 × 50 个 SWE-bench Verified 任务），**harness 演化本身造成质量波动**；从业者常把回归归因给模型。
- 【实测】**2609.40169** *ScholarEvolve*（正向对照）：AppWorld Challenge 上 Qwen3.5-27B 49.6% → 63.6%。
- 本地记录：`ducc_review/raw_literature_protocols.md:96` —— 全局文本规则与动态 note 都低于 H0；HAD 表 4 硬屏蔽比信息提示差 8.2 点。

【推断】外部证据与"宽触发/全局规则低于 H0"一致，但**没有一篇直接在 AppWorld 上做"注入式 note 组件 vs H0"的对照**；最接近的是 ASSAY 的 per-task masking 与 SkillBrowser 的 UER 诊断。

---

## 6. 我们没有找到的（信息缺口）

1. **把"成功轨迹上的触发率"写成接受硬门并给出统一阈值**的工作：没有。SkillBrowser 的 UER 是诊断指标不是门；GUARD 的 δ_noise 是任务级分数噪声，不是触发率；AgentSpec 报了规则 P/R 但没给"该多少才接受"。
2. **专门量化"注入一段自然语言 note（而非 skill / 记忆 / 系统提示）"对已解任务影响**的工作：没有。最接近的两篇都有偏移——2606.11627 注入的是训练期见过的特权上下文，2610.23554 注入的是 skill 正文。
3. **"regex / token 触发器 vs 语义 / 状态签名触发器"的直接对照实验**：没有。只找到 GUARD 的 `[iff]` 与 AutoRefine 的"激活边界 + 负边界用例"这类**做法**描述，没有把窄化前后的触发率/成功率并排报出来。
4. **AppWorld 上 harness 组件的公开负结果清单**：没有。只有间接证据（LLM 自写 skill +0.0pp、GEPA-Curator 的"失败信号可能有害"、Library Drift 的 false-positive injection）。
5. **把"学生自恢复概率"用于 AppWorld 触发门**的工作：没有。ReCoF 只在 OSWorld / Online-Mind2Web 上；AppWorld 的错误-自恢复基线我们没有外部数字。
6. **retention 门阈值的外部对齐值**（例如"已解任务上最多允许掉几个"）：只有 GUARD 的 h_max / δ_noise / μ_min 这一组，且是在它自己的 0–100 评分与 suite 规模下；换到我们 32 题二值面板没有现成换算。
7. **2025 年及以前的经典"prompt 规则副作用"量化**：本轮 arXiv 检索结果几乎全是 2026 年的，老文献（instruction-following 随指令数退化、prompt sensitivity）未系统检索。

---

## 7. 可执行建议（每条附最便宜的验证方式）

1. **给 −22.5pp 做归因分类，再决定修法**（借 2610.13287 的事后分解）。
   分三类：能力退化 / 输出·格式契约破坏 / 提前 commit 答案（2603.13351 的机制）。
   *最便宜*：零 GPU。取 10 个已解任务的 H0 vs H1 rollout，逐条 diff 注入后**第一步动作**与最终答案，判断"是答案变了，还是格式/顺序变了"。

2. **把"成功侧命中率"从诊断升级为接受硬门，并加"自恢复"维度**（借 2610.23554 的 UER + 2610.36471 的自恢复）。
   判据建议：成功轨迹观测命中率 ≤ 0.10（已有）**且** 命中后 k=2 步内学生自恢复率 ≤ 阈值（ReInBench 的基线是 ~50% / 73.3%）。
   *最便宜*：零 GPU。`scripts/audit_trigger` 已有成功侧命中率；只需在已有 rollout 上再统计"命中后 2 步内是否自恢复"，不需要新跑模型。

3. **把机制门改成反事实对照**（借 2612.21469 HintTrees）。
   机制收益 = guided − **unguided 续写**，而不是 guided 成功率本身；否则 +2.27pp 里混着"这些状态本来也会自恢复"。
   *最便宜*：若 22 个失败状态已有 base（H0）rollouts，直接配对算差值，零 GPU；没有则只补跑这 22 个状态的 unguided 续写。

4. **retention 门换成 GUARD / AutoRefine 式的"计数 + 逐例"门**（替换 CI 下界 > −2pp）。
   形式：`d(x) = y_H1(x) − y_H0(x)`；保全集 P（θ0 已能解的任务）上要求 **|{x∈P : d(x)<0}| ≤ h_max**、**净增益 > max(Hurt, μ_min)**，且**保全优先于修正**（AutoRefine）。32 题上建议 `h_max = 0`（保守模式）+ 允许一次 `[iff]` 窄化重试。
   *最便宜*：零 GPU。用已有 32 题 base/H1 rollout 离线重算，看当前组件在几个已解任务上 d<0（按 −22.5pp 推算约 2–3 个）。

5. **触发条件改成 `[iff <precondition>]` + 自动生成负边界用例**（借 2611.23476 / 2601.22758 / 2610.19386）。
   不再用"失败侧 token 出现率 ≥60%"，改为"失败 vs 成功对比导出激活边界"，并为每个组件自动生成 3–5 条"必须不触发"的负边界观测（可用 STRATA 式 contrast edge 找"表面相似但方向相反"的观测）。
   *最便宜*：零 GPU。在已有成功轨迹里按 token 重合度检索与 pattern 最相似、但轨迹成功的观测，人工/LLM 判定是否应触发——这批观测同时就是负边界用例。

（补充，非必需）**面板统计口径**：32 题单题 = 3.1pp，−5.47pp 只相当于 1.75 题；按 2607.12338 的口径先确认 32 题是否满足"保持成对结论"所需的任务比例，并用 avg@k（k≥3）替代单 seed（2609.08832 显示 AppWorld 单次 pass 率与五次全对率差 24 点）。*最便宜*：零 GPU，对已有 32 题结果做 bootstrap / 用现有多 seed 记录估 H0 的 seed 间方差。

---

## 附：本轮引用的 arXiv 条目

| id | 名称 | 用于 |
|---|---|---|
| 2606.11627 | When Context Returns: Robust Internalization in On-Policy Distillation | §1.1 Harm 定义与量级 |
| 2605.12978 | Useful Memories Become Faulty When Continuously Updated by LLMs | §1.2 已解题 54% 失败 |
| 2610.23554 | SkillBrowser: Selective Skill Exposure | §1.2 / §2 UER、BER |
| 2606.15390 | Not All Skills Help (ASSAY) | §1.2 / §5 因果异质性、AppWorld |
| 2605.19576 | Library Drift | §1.2 / §5 +0.0pp、false-positive injection |
| 2603.13351 | Prompt Complexity Dilutes Structured Reasoning | §1.3 100%→0–30% |
| 2607.19257 | Prompt Design at Scale (VeyraBench) | §1.3 规则数 N=80 塌陷 |
| 2610.13287 | Do Prompt Optimizers Break Requirements They Are Not Scored On? | §1.3 预注册退化 + 事后分解 |
| 2612.21469 | HintTrees: Counterfactual Credit Assignment | §1.4 / 建议 3 |
| 2503.18666 | AgentSpec: Runtime Enforcement for LLM Agents | §2 规则 P/R |
| 2610.36471 | When to Intervene? Errors and Self-Recovery (ReInBench/ReCoF) | §2 自恢复 54.8% |
| 2602.01532 | PRISM: Risk-Sensitive Selective Intervention | §2 代价导出阈值 |
| 2604.16683 | Rewind-IL | §2 over-trigger + conformal 标定 |
| 2611.13615 | Synapse-Control | §2 / §4 分类器决定是否发送 |
| 2609.24532 | Prompting Against Persona Drift | §2 时机 vs 内容 |
| 2611.23476 | GUARD: Stabilizing RSI with Regret Guidance | §3.1 / §4 Soft-HURT、`[iff]` |
| 2601.22758 | AutoRefine: Typed Agent Artifacts | §3.2 / §4 修正集/保全集 |
| 2612.27693 | gepa-guard (Demo) | §3.3 protected floor |
| 2608.07545 | DarwinX: Evolving Agent Harnesses | §3.4 有界退化 + 已解集合复测 |
| 2611.14326 | When Should Agents Remember? (FGSE) | §3.5 / §4 precondition |
| 2608.27311 | HarnessLens | §3.5 聚合分掩盖退化 |
| 2606.06324 | HarnessFix | §3.5 / §4 scoped repair |
| 2606.03087 | Learning to Solve, Forgetting to Retain (RLVR) | §3.5 retention 目标 |
| 2607.07436 | The Blind Curator | §3.5 退役门被静默关掉 |
| 2610.19386 | STRATA | §4 contrast edges |
| 2609.18304 | Rollback-Induced Reflection | §4 回滚 + 保留反思 |
| 2610.37651 | GEPA-Curator | §5 AppWorld、失败信号可能有害 |
| 2612.12902 | When Solver Progress Outruns Selection | §5 AppWorld verification plateau |
| 2606.09863 | From Confident Closing to Silent Failure | §5 AppWorld false success |
| 2609.08832 | Closing the Consistency Gap | §5 AppWorld 一致性差距 |
| 2607.12338 | How Many Tasks Are Enough for Agent Benchmark Decisions? | §5 / 建议 面板规模 |
| 2607.03691 | Don't Blame the LLM: Agent Harness Evolution | §5 harness 自身造成质量波动 |
| 2609.40169 | ScholarEvolve | §5 AppWorld 正向对照 |
