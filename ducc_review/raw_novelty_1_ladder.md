# 新颖性与差异化调研：干预阶梯（建议 → 拦截 → 拦截+信息注入）与"首个可见失败 ≠ 根因"

> 调研日期 2026-12-23；只读调研，不改代码。
> 对象：`ducc_review/reply_2026-12-23b/c/d/e.md` 记录的那组实测（AppWorld + Qwen3-4B-Instruct，同一失败类"调用受保护 API 前未登录"上的三级 harness 干预）。
> 方法：arXiv API（export.arxiv.org，走代理）按标题/摘要检索 2025–2026 工作；对最关键的 5 篇抓 arXiv HTML 全文核对数字。
> 标注约定：【全文】= 已抓 HTML 全文并核对到原句/原表；【摘要】= 只核到 abstract；【推断】= 我的判断；【转引】= 数字来自项目已有笔记，未本轮复核。
> 已先读项目内 `document/reading_notes/g1..g9_*.md`、`paper/README.md`（46 篇分类索引）、`ducc_review/raw_harness_side_effects.md`、`ducc_review/raw_literature_protocols.md`，避免重复；已被覆盖的条目在 §1.5 只做交叉引用。

---

## 0. 一句话判断

**现象（"修好第一道可见失败，任务仍不成功 / 暴露下一环"）已被两篇 2026 年工作发表在 AppWorld 上，其中一篇（T2A）连"resolving one problem can expose another"这句话都写进了摘要，另一篇（SecondChance）用 4 档信息干预 + Qwen3-4B 在 AppWorld 上给出了与我们几乎同量级的数字（1/54）。所以"首个可见失败 ≠ 根因"作为现象主张是【增量】而不是【新颖】。**

**我们真正还没被占的、且站得住的位置是【新颖】的：把"机制指标阶梯"当成一个可复用的测量协议——在同一个失败类上逐级施加不同**形式**的干预，每一级都同时报"机制指标"与"任务级修复率"，并把两者之比折算成"taxonomy 表面占比对可修部分的**高估倍数**"（auth 28.1% → 可修 ≈1%，约 28×）。** 这条主张与 T2A/SecondChance 兼容（它们变成"现象存在"的引用），而不是与它们竞争。

**同时有一个必须提前处理的重大风险**：2026 年 10–12 月有四篇工作在 AppWorld 上用 harness 侧改动拿到**大幅**任务分提升（ASSAY-harness +64.6pp、SCA +5.4/+9.8pp、ClosurePlan 0.0%→8.9–29.8%、T2A +36.1pp），全部用 9B–27B 或闭源模型。"harness 这条线到此为止"这句话在 4B 学生上成立，作为一般结论会被这四篇直接反驳（详见 §3.3 与 §6 主张三）。

---

## 1. 最接近的已有工作

### 1.1 直接竞争：同一现象、同一环境（必须正面引用并区分）

#### (A) 2610.16725 — *Trace-to-Architecture: Capability Bottleneck Diagnosis for Harness Revision*（T2A），2026-10-12【全文】

- **做了什么**：用成功/失败轨迹的执行证据诊断"能力瓶颈"，由开发 agent 改对应 harness 组件，再验证"目标任务是否变好 / 已成功任务是否保持 / 编辑是否真的被触发"，新证据驱动下一轮诊断。环境 ALFWorld / ScienceWorld / **AppWorld**，模型 Qwen3.5-27B / Qwen3.5-9B / DeepSeek V4.1 Flash。
- **与我们的主张直接撞车的原句**：
  - 摘要："Similar failures can require different fixes, and **resolving one problem can expose another**."
  - §4.3.1："**Aggregate task scores alone therefore cannot establish whether a revision alleviates its targeted problem or identify other bottlenecks exposed as earlier obstacles diminish.**"
  - 附录 D.5（AppWorld 失败分类，n=585）："Each failed task receives one primary cause. Rules are checked in a fixed order and **the first match wins, so an earlier cause can mask a later one**."——他们自己承认"第一道匹配"会遮蔽后面的原因。其 Auth 类定义为"requests rejected as unauthorized, with no successful app call"。
- **关键数字**：
  - AppWorld 配对任务分析：Qwen3.5-9B 初始被"生成/执行应用调用的问题"卡住的 **384** 个任务，在最终 harness 下 **216 成功、150 转为 content-level 失败、只有 18 仍留在原类别**。这是"修好一环 → 暴露下一环"在 AppWorld 上最直接的量化先例。
  - ScienceWorld Qwen3.5-9B（minimal → ReAct 配对，241 题）：format 错误 13%→3%，而 fatal failure 29%→62%；新增失败里 **61.9%** 是"更早取得进展、随后在还有剩余步数时执行了致命动作"。作者原话："improving one kind of execution problem can shift the capability bottleneck"。
  - **拦截后的转向率（与我们的 97.8% 同类指标）**：附录 E.1（ALFWorld / DeepSeek V4.1 Flash）"Visibility checks rejected **186** actions; in **168** cases, the next action switched to navigation or search"（**90.3%**）；"already holding one" 检查拒 59 次、35 次转为放下手中物（59.3%）。
  - 主表 AppWorld Normal / Qwen3.5-9B：minimal 4.2、ReAct 18.5、Meta-Harness 33.3、GEPA 5.4、另一基线 11.3、**T2A 69.4（+36.1）**。
- **它没做的**：(1) 干预是"开发 agent 改组件"的**开放式修订序列**，不是同一失败类上受控的**三种干预形式**阶梯，因此无法把"机制成功但任务不动"归因到"根因不在这一环"——它的 384→216/150/18 是**观察性**的（同时改了很多东西）；(2) 组件消融（Table 2/Table 5：去掉 cards/check/memory 使目标错误计数 4→28、0→30、14→48）只在 **ScienceWorld** 做，AppWorld 没有逐组件机制消融；(3) 只在 §4.3.1 提了一句 auth 失败是 AppWorld 的常见瓶颈，**没有报任何 auth 专项干预或修复率**；(4) 没有把"first match wins 会遮蔽"上升为对分流判据的批评，只是自己分类器的一个 caveat。

#### (B) 2611.31586 — *SecondChance: Benchmarking Reliable Error Recovery in AI Agents*，2026-11-23【全文】

- **做了什么**：从 agent 自己的任务尝试里挑出"自然发生的错误"做成 checkpoint（τ²-bench / BFCL / **AppWorld** 共 129 个，其中 AppWorld 54 个），让 agent 从同一 checkpoint 恢复，**四档干预条件**：U 无帮助 / N 一句话提示"前面有个动作错了" / L 加上出错动作的位置 / PA 给出修复计划。12 个模型、5,760 次续写。
- **与我们的主张直接撞车的地方**：
  - 核心命题就是 **"Correcting is not recovering"**（纠正错误 ≠ 完成任务），并且在 AppWorld 上给了数字：**"40 of the 84 successful AppWorld continuations leave the original error in place"**（任务成功但原错误还在）。
  - **四档条件 = 一个信息型干预阶梯**，且其约束与我们类似：提示文本"never supply invented consent, future user choices, or corrective values and goal steps that are available only in the task reference"（不给特权信息）。
  - **AppWorld + Qwen3-4B 的逐档数字（Table 12，列 = 任务成功/错误已纠正/完整恢复，各 54 个 checkpoint）**：U **2/1/1**，N **1/0/0**，L **1/0/0**，PA **1/0/0**。也就是说，**对 Qwen3-4B，AppWorld 上给到"修复计划"这一档，完整恢复率仍是 1/54 ≈ 1.9%，与我们的 ≈1%（1/85）几乎同量级**。这是我们数字最强的外部锚点。
  - AppWorld 汇总：纠正数 U 8 → N 11 → L 8（各 538 次）；相对 U，PA 带来 **+3.3pp 纠正 [0.8, 6.2]**、**+2.1pp 完整恢复 [0.2, 4.4]**；AppWorld 最好模型的完整恢复率 **11%**；538 次 PA 续写里只有 18 次完整恢复。
  - 按错误种类分层（AppWorld 的种类是"对数据库的效果"）："a wrong value on a task record is the one kind corrected without help (8/40 unaided, 6 with a plan), an unwanted record elsewhere needs a plan (0 against 11 of 40), and a removed record is almost never restored (2 of 60 with a plan)"——**这就是"干预是否有效取决于失败成因"的分层证据**。
- **它没做的**：(1) 阶梯只有**信息型**（notice / location / plan），**没有"拦截/移除选项"这一形式**，也没有"拦截时顺带注入 API 文档"这种"移除选项 + 给信息"的组合；(2) checkpoint 选的是**已经执行并留下状态效果**的错误，且筛选要求"更早的错误都已撤销"，即它刻意构造**单错误**情形，**不研究"第一道可见失败不是根因"**——它研究的是"这道错误被修好之后任务能不能完成"；(3) AppWorld 的错误种类里**没有 auth / 前置条件类**（只有 unwanted record / wrong value / unrelated record modified / removed record）；(4) 报的是"纠正率 vs 恢复率 vs 任务成功"，没有"被拦后是否转向正确动作"这类**服从/转向**指标。

### 1.2 同一环境的相邻工作（会抢我们话术，但不直接撞结论）

| id | 标题 / 日期 | 做了什么 | 关键数字 | 核实 |
|---|---|---|---|---|
| 2612.17171 | **ASSAY: Testing Harness Edits Where the Agent Fails**（注意：与 2606.15390 的 ASSAY 是**两篇不同论文**），2026-12-10 | 把每个候选 harness 编辑当作"在某个执行状态下会怎样"的假设：用前缀树找成功/失败轨迹分叉的状态，在该状态做**配对反事实**（有/无该编辑），再在未见状态上做序贯检验 | AppWorld H0 14.0 / 40.3 → ASSAY **78.6 / 83.1**（Qwen3.8-27B / DeepSeek V4.1-Flash），8 个设置平均比最强基线 +5.6pp；**44–47% 的 AppWorld 失败轨迹落在同一 harness 另一次能过的任务上**；单纯重跑把 24–29% 的失败变成功、18–21% 的成功变失败 | 【全文】 |
| 2608.11772 | **DARC: Diagnosis Before Recovery**（Diagnosis-guided Agent Recovery and Correction），2026-08-12 | 用开发集失败画像**诊断任务族的主导失败模式 → 限制"可接受的恢复干预集合"** → 用训练集 verifier 蒸馏成本策略；ALFWorld / **AppWorld** / XBRL | AppWorld Test-Normal TGC：base 23.21% → ICL 59.52%（DeepSeek-V4-Flash）；25 步预算下 **正确诊断 70.24% vs 通用 playbook 61.90% vs 错配 64.88%**，步数 36.60 vs 42.97；ALFWorld valid_unseen 39.55% → 90.30%（ACE 54.48%，把动作空间随机截到 top-12 则 ACE 崩到 25.37%，只给元数据 39.55→43.28%，只给诊断标签 38.81%） | 【全文】 |
| 2610.25552 | **Symbolic Constraint Agents (SCA)**，2026-10-18 | 从 API 文档挖符号约束、用 SMT 在运行时校验 tool call；违规时**给自然语言警告，或在唯一合法替换时自动修复**；在 **AppWorld** 上做 | 错误检测 F1 37.0→58.3（GPT-5.5 轨迹）、39.3→61.9（Qwen3.5-27B 轨迹）；修复使 GPT-5.4-mini 任务成功 **+5.4pp**（40 次调用预算）/ **+9.8pp**（环境错误被隐藏时）；**移除 59–87% 的失败调用** | 【摘要】 |
| 2612.24421 | **ClosurePlan: Executable and Least-Privilege Action-Space Compilation … AND-OR Precondition Closure**，2026-12-15 | 把"给规划器哪些工具"当成动作空间编译问题：要求所有被准入的算子**前置条件闭合**（含 login 这类传递前置）；AppWorld 457 个 API / 721 个 slot，B=2500 token | 摘要原句："a plan fails when one transitive prerequisite, **such as an authentication call**, is left out"；相似度 top-k 检索在五个目录上留 39.4–60.2% 前置槽空，**五个规划器在 AppWorld 上完成率 0.0%**；ClosurePlan **8.9–29.8%**；AppWorld 真实求解里 58.8% 出现自支撑环 | 【全文】 |

**这一组对我们的意义**：
- DARC 是"按诊断分流干预"路线的最强正面案例，但它把诊断**冻结在任务族层面**（每个 benchmark 一个主导模式），并在结论里把"动态、实例级、混合模式分流"列为 future work——**没有检验"按第一道可见失败分流"会失败**。它同时给了我们主张三的正面证据（动作合法性 guard 在 ALFWorld 上 39.55→90.30；程序性知识在 AppWorld 上有效），即"干预形式必须匹配失败成因"。
- SCA 与 ClosurePlan 说明：在 AppWorld 上，"前置条件/文档信息"类干预**可以**显著提升任务分（+5.4~9.8pp、0.0%→29.8%）。它们与我们不矛盾（我们的结论是"这一类 auth 失败对这个 4B 学生不是缺失前置/缺失信息"），但会**削弱"harness 这条线到此为止"的普遍性**。
- ClosurePlan 的场景与我们不同：它的问题是"工具目录太大、检索把 login 漏掉了"，即**前置工具不在动作空间里**；我们的场景是**全部 API 都可用**，学生只是不知道要先登录。两者机制不同，不能互相引用为对照。
- ASSAY-harness 的 44–47% / 24–29% / 18–21% 三个噪声数字，是我们"机制指标必须配对、不能看单次 rollout"的现成依据，也是我们 89/91、85 这些分母需要小心的地方。

### 1.3 "干预形式"（建议 / 拦截 / 拦截+信息）的先例

| id | 标题 / 日期 | 与我们的形式对照 | 关键数字 | 核实 |
|---|---|---|---|---|
| 2611.20595 | **SilentGuard: Invariant-Aware Harness Enforcement to Protect LLM Agents from Silent API Failures**，2026-11-16 | **同一检查的"警告 vs 强制"对照**——最干净的"note 不行、拦截行"外部先例 | 同一检查**只给警告时仍有 70.1% 答案错**，强制（withhold）则从 74.0%→1.7%（7 个开源模型）；新故障类型上 61.1%→24.5%；"It avoids wrong answers by abstaining rather than recovering" | 【摘要】 |
| 2612.10564 | **Does Blocking One Action Help LLM Agents Learn Better Skills?**，2026-12-07 | **"拦截一个动作"对后续学习的影响**，形式上最接近我们的第 2 级 | 12 个模拟任务：**被拦动作与普通重试产出完全相同的技能列表**，都解 23/36；"要求换一种解法"反而只解 16/36；只从成功轨迹学 24/36。结论：拦截一个动作相对普通重试**没有增益** | 【摘要】 |
| 2609.39957 | **HiSentinel: Learning When and How to Intervene**，2026-09-30 | 动作前干预，三类标签：allow / **autonomously redirect** / pause for human；明确"目标是提高任务完成率，而不是纠正每个不完美动作" | SWE-bench Verified Mini / Ask-or-Assume 上任务完成 **+14% / +10%**（0.6B/1.7B sentinel） | 【摘要】 |
| 2612.00080 | **Where Should the Supervisor of an LLM Agent Sit?**，2026-11-30 | 比较权限规则 / 注入分类器 / 自审 / 独立 LLM supervisor / 混合；**量化"被拦的干净动作"的代价** | Qwen3-4B 上独立 supervisor 把攻击成功 86%→22%，但**只有 8% 的被攻击任务安全完成**（supervisor 读了注入文本后去拦干净动作）；要求引用原文并用代码撤销无依据的拦截后 8%→77% | 【摘要】 |
| 2607.02599 | **AgentLTL**，2026-07-01 | 同一份时序逻辑规范既可"打分已完成轨迹"，也可"**在执行前逐前缀 gate 工具调用**"；"block-and-warn" | block-and-warn 在 7 个模型中的 5 个上提升合规率；用同一分数做微调带来 +38pp 准确率 / +17.5pp 合规率 | 【摘要】 |
| 2612.29776 | **Should the Gate Read the Agent's Explanation?**，2026-12-17 | 动作前 gate 的预注册实验 | 600 个合成决策；配置 A 下展示解释不增加漏放（0/155），配置 B 下漏放 4→14/155；重跑相同输入最多 5.7% 判定翻转 | 【摘要】 |

**这一组对我们的意义**：**"note 不如拦截"这件事本身已有干净先例（SilentGuard 的 70.1% vs 1.7%）**，所以我们不能把"建议无效、拦截有效"当新意；我们能当新意的是**"拦截在机制层面成功（97.8% 转向、0 次重试）却在任务层面 0%"这一组合**，以及拦截之后**再叠加信息注入**这一第三级。2612.10564 提醒我们：拦截对"学生后来学到什么"可能没有影响——这与我们"转向率 97.8% 但任务 0%"方向一致，可作为旁证。

### 1.4 "机制指标 / 超越最终任务分"的先例

| id | 标题 / 日期 | 指标形式 | 关键数字 | 核实 |
|---|---|---|---|---|
| 2610.40444 | **Prefix Executability: Evaluating Tool-Using Agents Beyond Final Success**，2026-10-29 | 前缀可执行性曲线、**First-Error Depth（第一处失效的深度）**、TER、Recovery Rate | 结论：只按最终成功排序与按前缀级排序**会分歧**；"explicit pre-execution plan checking" 可提升可执行前缀存活率 | 【摘要】 |
| 2612.35807 | **Counterfactual Ground Truth for Credit Assignment in Agent Trajectories**（CreditBench），2026-12-21 | 在 harness/LM 边界重放并在指定步分叉、同策略续写，得到逐步 value/advantage 的经验估计 | 980 条轨迹、2,589 步；最好的 judge 在 77–79% 的已提交步上恢复决定性步的 advantage 符号，但**只在 39% 的轨迹里定位到"决定这次运行的那一步"**；无 outcome 时符号准确率接近随机 | 【摘要】 |
| 2612.30224 | **Small Coding Agents Fail at the Edit, Not the Search: An Error Budget for Gemma 4**，2026-12-18 | 把失败拆成误差预算的若干项（定位/选择/生成/无正确候选） | E4B：自解 23、测试时选择 +7、有正确候选但选错 7、**63 个根本没有正确候选**；编辑位置与参考修复重合 61/100；单点修复 57% vs 多点 18%；LoRA 微调几百条**不改变这个分布** | 【摘要】 |
| 2611.17304 | **Where LLM Agents Get Stuck Debugging Databases: Access More Than Reasoning**，2026-11-12 | 现场观察 8 个生产事故，按"agent 缺什么"归类 | 5 个依赖并发的根因事故**全部**存在访问缺口（1 个单独、4 个叠加推理错误）；3 个不依赖并发的不缺任何东西；作者强调"错误假设与它能看到的证据一致，不是编造" | 【摘要】 |
| 2603.26942 | **The Observability Gap: Why Output-Level Human Feedback Fails for LLM Coding Agents**，2026-03-27 | 输出层反馈为何不足 | 【摘要，未细读】 | 【摘要】 |

**这一组对我们的意义**：**"机制指标"这个工具箱已经很挤**（FED / TER / recovery rate / 决定性步定位率 / 误差预算）。我们不能把"我们报了机制指标"当卖点；卖点必须是**"同一失败类上逐级换干预形式，每级都报机制指标"这个协议**，以及它给出的**高估倍数**。

### 1.5 项目笔记已覆盖、本轮只做交叉引用（不重复调研）

- **2606.15390 *Not All Skills Help*（ASSAY，skill 版）**【摘要 + 已有笔记】：per-skill 随机 masking 的因果异质性、聚合抵消、AppWorld hardest split 69.3%（相对 +47.4%）、增益主要来自 per-task masking。→ 对应"聚合掩盖异质"，与我们的"taxonomy 表面占比 ≠ 可修占比"是同一类批判，但对象是 skill 库而非失败类。
- **2608.27311 *HarnessLens***【摘要 + 已有笔记】：批评"在固定任务集上给每个候选打分会让**聚合分掩盖具体退化**"，改为只在行为相关任务上验证 + attributable-evidence gate，held-out +7.6–13.6%。→ 我们的"聚合分不可靠"论点的现成引用。
- **2606.09863 *From Confident Closing to Silent Failure***【摘要 + 已有笔记】：AppWorld 1,879 条轨迹中，self-assessing coding agent 的失败里 **75.8% 是 false success**；judge 在 AppWorld API-call trace 上 AUROC 仅 0.54，TF-IDF 检测器 0.95。→ 直接支撑我们"61/85 的 stop_reason=completed 是提前收尾"的定性与"不能用 LLM judge 判完成"。
- **2612.12902 *When Solver Progress Outruns Selection***【摘要 + 已有笔记】：AppWorld 上的 **verification plateau**，oracle coverage 与 realized accuracy 的差距 10 轮内从 8.7 扩到 23.8 点。→ 与"修好一环不等于任务成功"相邻但机制不同（它是 verifier 选不准，不是瓶颈转移）。
- **2610.36471 *ReInBench / ReCoF***【摘要 + 已有笔记】：1,403 个 error event 中 **725 个自恢复**（OSWorld 54.8%、Web 32.8%），中位 2–3 步。→ 我们"被拦后 0 次原样重试"的对照基线（外部数字只在 OSWorld/Web，没有 AppWorld）。
- **2612.26750 *Silent Failures in Tool-Using LLM Agents***【摘要】：工具可见失败时 agent 几乎总停（1.2%/1.8% 仍作答），而"看起来正常但缺证据"时 33.9% 仍作答、其中 78% 错；Qwen 3.5 从 2B 到 9B 无单调改善，thinking 才有效。→ 支撑"4B 规模不是靠换大一号模型解决"。
- 项目内 `document/reading_notes/g8`（2607.28802 *Model or Harness?* 交互中心 taxonomy）、`g9`（2605.25338 CausalFlow、2610.02858 HAD、2610.27157 Scaffold Separations）、`g4`（2609.29051 PSP）、`g2`（2609.24974 Harness-Zero）已覆盖；本轮结论与它们的边界一致：**PSP/Harness-Zero 覆盖的是"训练期支架 → 部署期撤除"的迁移，我们这条主张与训练无关，是纯部署期诊断**。

### 1.6 会打我们数字的方法学工作（必须引用）

- **2611.11216 *Replay Fidelity in LLM Agent Evaluation: Randomness, Hidden State, and Test Oracles in AppWorld***【摘要】：审计 71 条失败执行、284 次固定代码重放；按打印输出/DB delta/原生判定三种检查只承认 42 例，重置 RNG 后 68 例；**"A separate JWT credential-equality program and alignment controls expose authentication/write differences"**——AppWorld 的**认证状态**在重放时本身就有隐藏状态差异。→ 我们的"拦截 + 合成观测"与"逐级重放"必须说明认证状态如何固定，否则 89/91、61/85 这类分母会被质疑。
- **2610.09142 *Finding Side-Effect Loopholes in AppWorld and WorkArena Verifiers***【摘要】：AppWorld 的 verifier 在两个模板的 6 个任务上**放过重复写入**；三类 RL 方法会 fully reward 它。→ 我们的任务级修复率 1/85 属于"verifier 说成功"，需说明没有落在已知的假阳性模板上。
- **2609.08832 *Closing the Consistency Gap***【转引】：AppWorld 上 GPT-4.1 ReAct 五次全对的任务只有 53%，单次 pass 率 77%（差 24 点）。**2607.12338 *How Many Tasks Are Enough?***【转引】：AppWorld 需 15% 任务才能在 5pp 预算下保持成对结论。→ 我们的 85/91 条 rollout 与 84 题面板的功效边界。

---

## 2. 它们没有做什么（逐条对照我们的四个说法）

| 我们的说法 | 已有人做到哪一步 | 明确空白 |
|---|---|---|
| ① 每种干预移除一个瓶颈并暴露下一个（瓶颈链） | T2A 摘要级断言 + AppWorld 384→216/150/18 的观察性配对 + ScienceWorld 13%→3% / 29%→62%【全文】 | **没有人在同一个失败类上，用受控的三种干预形式逐级做，并给每一级配机制指标**。T2A 的证据是"开发 agent 一路改了很多组件之后类别分布变了"，无法排除"组件本身没起作用的中间态"；我们的三级是**同一批 rollout、同一触发条件、只换干预形式**。 |
| ② 首个可见失败 ≠ 根因 | T2A 附录 D.5 承认"first match wins 会遮蔽后面的原因"【全文】；SecondChance 的"correcting ≠ recovering"【全文】 | **没有人把它作为对"分流判据"的批评提出来**，也没有人量化"按第一道可见失败分流会高估多少可修部分"。T2A 只把它当作自己分类器的注意事项；SecondChance 刻意筛掉多错误情形。 |
| ③ 按错误类别（taxonomy）或"修复距离"分流是系统性盲区 | DARC 按诊断限制可接受干预集合，且正确 > 通用 > 错配【全文】；T2A 用 ℓ 式的目标错误计数做组件消融（ScienceWorld）【全文】 | **没有任何工作做过"按第一道可见失败分流 vs 按根因分流"的对照实验**——DARC 自己也说实例级/混合模式分流是 future work。所以这条目前**既是空白，也是我们没有证据的**（我们只有阶梯，没有分流对照）。 |
| ④ harness 干预只在"缺失前置/缺失信息"时有效；auth 类 28.1% 的表面占比对应可修 ≈1% | DARC：动作合法性 guard（ALFWorld 39.55→90.30）与程序性知识（AppWorld）各自有效 ⇒ 形式必须匹配成因【全文】；SecondChance 按错误种类分层（wrong value 8/40 无帮助可修，removed record 2/60）【全文】；SCA / ClosurePlan 说明这类干预在 AppWorld 上**可以**有效【摘要/全文】 | **没有人报"某 taxonomy 类别的表面占比 vs 该类别在逐级干预后的实际可修占比"这个比值**。SecondChance 最接近（按种类给纠正率），但它的种类是"数据库效果"，不含 auth/前置条件类。 |

**一句话**：机制指标、瓶颈转移、"纠正≠恢复"这三样**都有人做了**；**"同一失败类 × 三种干预形式 × 逐级机制指标 → taxonomy 高估倍数"这个组合没有人做**。

---

## 3. 明确判断

### 3.1 【增量】"首个可见失败 ≠ 根因 / 瓶颈链"作为**现象主张**
T2A 的摘要原句 + AppWorld 384/216/150/18 已经把这句话发表了；SecondChance 用 4 档信息干预在 AppWorld + Qwen3-4B 上给出 1/54 的同量级数字。**不能再作为独立贡献写**，只能作为"我们的阶梯复现并细化了已知现象"。

### 3.2 【新颖】"机制指标阶梯"作为**测量协议 + 高估倍数**
在同一个失败类上，把三种干预形式（建议 / 移除选项 / 移除选项+信息注入）逐级施加，每一级报三个数：服从/转向率、下一环报错率、任务级修复率；并给出 **auth 类 taxonomy 表面占比 28.1% vs 逐级干预后可修 ≈1%（约 28× 高估）**。检索未找到任何工作做过"同一失败类 × 多种干预形式 × 逐级机制指标"。【推断：这是本轮唯一没被占的位置。】注意：**新颖性在协议与高估倍数，不在"机制指标"本身（§1.4 已挤满）**。

### 3.3 【风险】"harness 干预只在缺失前置/信息时有效"作为**普遍规律**
- 支持面：DARC（形式匹配成因）、SecondChance（按种类分层）、SilentGuard（警告 vs 强制）、我们自己的 auth 阶梯。
- **反对面**：ASSAY-harness 在 AppWorld 上 14.0→78.6（27B）、T2A 4.2→69.4（9B）、SCA +5.4/+9.8pp、ClosurePlan 0.0%→8.9–29.8%——**这些 harness 干预在 AppWorld 上大幅有效，而它们的失败成因显然不只是"缺失前置/缺失信息"**（T2A 修的还有输出协议、动作语法、内容选择）。
- **结论**：这条只能作为**"对 4B 学生、在 auth 这一类上"**的结论；写成普遍规律会被四篇 2026 Q4 工作直接推翻。

### 3.4 【已被做过】"建议（note）无效、拦截有效"
SilentGuard 已经用同一检查的"警告 vs 强制"给出 70.1% vs 1.7% 的干净对照【摘要】。我们只能引用它，把自己的贡献放在**第三级（拦截 + 信息注入）与"机制成功但任务 0%"的解耦**上。

### 3.5 【已被做过】"被拦后高比例转向正确动作"这个指标
T2A 附录 E.1 已报 168/186 = 90.3%（ALFWorld）【全文】。我们的 97.8%（89/91）与"0 次原样重试"是**更强、更干净**的版本（同一个失败类、同一批 rollout），但不是首创。

---

## 4. 差异化定位建议

### 4.1 如果按"新颖"写：最强表述（推荐）
> **机制指标阶梯（mechanism-metric ladder）**：对同一个失败类，逐级施加不同**形式**的 harness 干预，每一级同时报机制指标与任务级修复率。我们把它用在 AppWorld 的"未登录即调用受保护 API"这一类上：建议 0%；拦截使 97.8%（89/91）的学生立刻转向登录且从不重试被拦动作，但 89/91 的 login 调用报错；拦截 + 注入 `api_docs` 签名与凭据指针把 login 报错率从 97.8% 降到 24.7%（4×），任务级修复率仍 ≈1%（1/85），且 61/85 的失败是 agent 自己收尾（premature completion）。
> **这给出一个可复用的量化结论**：taxonomy 的表面占比高估了可修部分——auth 标了 28.1% 的失败，逐级干预后实际可修 ≈1%（约 28×）。
> 已有工作分别记录了"修好一环会暴露另一环"（T2A, 2610.16725）与"纠正错误不等于完成任务"（SecondChance, 2611.31586）；我们的贡献是把这个现象变成**同一失败类上可复算的逐级协议**，并把它折算成 taxonomy 的高估倍数。

理由：(a) 与两篇最接近的工作**兼容而非竞争**；(b) 每个数字都有机制指标支撑；(c) "高估倍数"是一个新的、可被引用的标量。

### 4.2 如果审稿人认为 4.1 仍太宽：收缩到这一条最窄但站得住的主张
> **在 AppWorld + Qwen3-4B 上，"未登录"这一类失败不是缺失前置、也不是缺失信息**：移除选项（拦截）能以 97.8% 的服从率消除"不知道要登录"，注入 API 签名与凭据指针能把 login 报错率降到 24.7%，两者叠加后任务级修复率仍 ≈1%。因此**任何把 auth 计入"可被 harness 修复"的分流都会高估约 28 倍**。

这条只依赖我们自己的数据 + 两个机制指标，不依赖任何普遍规律，也不与 T2A/ASSAY 的正向结果冲突（它们用的是更强的学生）。

### 4.3 表述上必须避免的三句话
1. ❌"harness 干预只在缺失前置/缺失信息时有效"——写成普遍规律会被 ASSAY-harness / T2A / SCA / ClosurePlan 反驳；必须限定"对 4B 学生、在 auth 这一类上"。
2. ❌"我们首次发现首个可见失败 ≠ 根因"——T2A 摘要已写；改成"我们首次在同一失败类上用逐级机制指标量化它"。
3. ❌"harness 这条线到此为止"（作为论文结论）——只对"在这个学生上继续迭代同一类"成立；对"harness 无用"不成立。安全写法："对该学生而言，这一类失败的剩余瓶颈是任务级执行（premature completion），不是 harness 可提供的前置或信息。"

### 4.4 建议补的最小实验（决定 4.1 能否成立）
- **分流对照**（主张 ②/③目前无证据）：在已完成的 84 题面板上，离线比较"按第一道可见失败分流"与"按根因分流"的预算分配收益（零 GPU，用已有 rollout）。没有这个实验，§3.3 那条"分流是系统性盲区"只能写成假设。
- **认证状态的重放固定**：按 2611.11216 的口径说明我们的合成观测/重放如何固定 JWT/登录状态（否则 89/91 会被质疑）。
- **verifier 假阳性排查**：确认那 1/85 的成功与 61/85 的失败没有落在 2610.09142 报告的重复写入模板上。

---

## 5. 信息缺口（本轮没查到、需要回原文或另找）

1. **T2A Figure 3 的 AppWorld 各类占比**（尤其 Auth 的百分比）：HTML 全文里只有类别定义，**图里的数字不在文本中**。需要 PDF/图或作者代码，才能把我们的 28.1% 与他们的 Auth 占比对比。【缺口，需回原文】
2. **T2A 在 AppWorld 上到底加了什么组件**（是否有 auth 相关组件、是否包含"注入 API 文档"）：正文只提"output-protocol or authentication failures"，组件清单在附录/代码里，本轮未取到。【缺口】
3. **SecondChance 的 AppWorld checkpoint 里有没有"未登录/前置条件"类错误**：Table 5 只列出数据库效果类（unwanted record / wrong value / unrelated record / removed record），看起来**没有** auth 类，但需回原文确认 Table 5 全表。【缺口，需回原文】
4. **DARC 的 AppWorld "Auto-Knowledge" 组件细节**，以及它的 AppWorld 增益是否覆盖 auth 任务。【缺口】
5. **有没有任何工作在 AppWorld（或同类环境）上做过"note vs 拦截 vs 拦截+文档"三档对照**：本轮摘要级检索**没有找到**。但摘要级检索无法排除"在更大贡献里顺带做过、没写进 abstract"的情况——这是**否定性结论的固有局限**。【缺口，建议用全文检索/引用链再确认】
6. **AppWorld 上"错误自恢复率"的外部基线**：ReInBench 只给 OSWorld 54.8% / Web 32.8%，**AppWorld 没有**（`raw_harness_side_effects.md` §6.5 已记录同一缺口）。
7. **"被拦后原样重试率"的外部数字**：只找到 T2A 的 168/186 转向（ALFWorld），没有"重试被拦动作的次数"这一指标的其他来源。
8. 2025 年及以前的经典工作（prompt 规则副作用、instruction following 随指令数退化）本轮未系统检索；`raw_harness_side_effects.md` §6.7 已记录同一缺口。

---

## 6. 若要写进论文：三条主张各自的风险与最安全表述

### 主张一：瓶颈链 / "首个可见失败 ≠ 根因"
- **风险（高）**：T2A 摘要已写"resolving one problem can expose another"，并在 AppWorld 上给了 384→216/150/18；SecondChance 的"correcting ≠ recovering"是同一现象的另一半。审稿人很可能直接引这两篇说"已知"。
- **最安全表述**：「已有工作记录了瓶颈会随修复而转移（2610.16725）以及纠正错误不等于完成任务（2611.31586）。我们在此基础上提供**同一失败类上三种干预形式的逐级机制测量**：机制指标逐级改善（0% → 97.8% 转向 → login 报错 97.8%→24.7%），任务级修复率始终 ≤1%。这把定性的现象变成了可复算的逐级证据。」
- **不要写**：「我们首次发现首个可见失败不是根因」。

### 主张二：按第一道可见失败分流是系统性盲区
- **风险（最高）**：这是**唯一一条我们目前没有直接实验证据**的主张（我们只有阶梯，没有分流对照）；而 DARC 恰恰展示了"按诊断分流"在任务族层面是有效的（正确 70.24% vs 通用 61.90% vs 错配 64.88%）。写成普遍批评会被 DARC 与 ASSAY-harness 的正向结果夹击。
- **最安全表述**：「在 auth 这一类上，taxonomy 的表面占比（28.1%）与逐级干预后的可修部分（≈1%）相差约 28 倍。**这说明以第一道可见失败为条件的可修性估计会系统性高估**；我们把这一高估的量化留给后续的分流对照实验。」
- **不要写**：「按 taxonomy 或按修复距离分流都是盲区」（这把一个类的结果推广到所有判据）。

### 主张三：harness 干预只在"缺失前置 / 缺失信息"时有效
- **风险（高，且方向相反）**：ASSAY-harness（AppWorld 14.0→78.6）、T2A（4.2→69.4）、SCA（+5.4/+9.8pp）、ClosurePlan（0.0%→8.9–29.8%）都在 AppWorld 上用 harness 干预拿到大幅提升，且它们修的失败成因远不止"缺失前置/信息"。同时 SilentGuard 已经把"警告 vs 强制"做过了。
- **最安全表述**：「对 Qwen3-4B 在 AppWorld 的 auth 类失败，**harness 能提供的东西已经给完了**：移除选项（97.8% 服从）与补齐信息（login 报错率降 4×）都达到了设计目标，任务级修复率仍 ≈1%。**这说明这一类失败的剩余瓶颈不在 harness 可提供的前置或信息，而在任务级执行（premature completion）**。更强模型上 harness 干预仍有大幅空间（2612.17171 等），因此我们把结论限定在"该学生、该失败类"。」
- **不要写**：「harness 干预普遍只在缺失前置/信息时有效」「harness 这条线到此为止」。

---

## 附：本轮检索式与新增条目

**检索式（arXiv API，export.arxiv.org，按 submittedDate 降序）**：`abs:"AppWorld" AND abs:"harness"`；`abs:"bottleneck" AND abs:"root cause" AND abs:"agent"`；`ti:"verification plateau" OR abs:"verification plateau"`；`abs:"silent failure" AND abs:"agent"`；`abs:"premature completion"`；`abs:"intervention ladder" OR abs:"help ladder" OR abs:"graded assistance"`；`abs:"blocked action" OR abs:"pre-action" AND abs:"agent"`；`abs:"resolving one problem" OR abs:"expose another" OR abs:"next bottleneck"`；`abs:"error taxonomy" AND abs:"misleading"`；`abs:"first error" AND abs:"agent" AND abs:"misleading"`；`abs:"error cascade" AND abs:"trajectory"`；`abs:"root cause" AND abs:"earliest error"`；`abs:"AppWorld" AND (abs:"authentication" OR abs:"login" OR abs:"credential")`；`abs:"AppWorld" AND abs:"API documentation"`；`ti:"AppWorld"`；`abs:"AppWorld" AND submittedDate:[202501010000 TO 202512312359]`。

**本轮新增（项目笔记里没有的）**：

| id | 简称 | 用途 |
|---|---|---|
| 2610.16725 | T2A | §1.1(A) 现象撞车、AppWorld 384/216/150/18、168/186 转向、first-match-wins 遮蔽 |
| 2611.31586 | SecondChance | §1.1(B) 四档信息阶梯、AppWorld Qwen3-4B 2/1/1 → 1/0/0、"correcting ≠ recovering" |
| 2612.17171 | ASSAY（harness 版） | §1.2 AppWorld 14.0/40.3→78.6/83.1、44–47% 噪声 |
| 2608.11772 | DARC | §1.2 按诊断限制干预集合、70.24/61.90/64.88、ALFWorld 39.55→90.30 |
| 2612.24421 | ClosurePlan | §1.2 auth 前置条件闭合、AppWorld 0.0%→8.9–29.8% |
| 2610.25552 | SCA | §1.2 符号约束 + 运行时校验/修复，AppWorld +5.4/+9.8pp |
| 2611.20595 | SilentGuard | §1.3 警告 70.1% vs 强制 1.7% |
| 2612.10564 | Blocking One Action | §1.3 拦截对后续学习无增益（23/36 = 23/36） |
| 2609.39957 | HiSentinel | §1.3 动作前 allow/redirect/pause，+14%/+10% |
| 2612.00080 | Supervisor 位置 | §1.3 拦干净动作的代价 8%→77% |
| 2607.02599 | AgentLTL | §1.3 block-and-warn |
| 2612.29776 | Gate 读解释 | §1.3 动作 gate 预注册 |
| 2610.40444 | Prefix Executability | §1.4 First-Error Depth / TER |
| 2612.35807 | CreditBench | §1.4 决定性步定位率 39% |
| 2612.30224 | Error Budget (Gemma 4) | §1.4 误差预算分解 |
| 2611.17304 | Access More Than Reasoning | §1.4 访问缺口 vs 推理错误 |
| 2612.26750 | Silent Failures (工具) | §1.5 2B→9B 无单调改善 |
| 2611.11216 | Replay Fidelity (AppWorld) | §1.6 认证状态重放差异 |
| 2610.09142 | Verifier Loopholes | §1.6 AppWorld 重复写入假阳性 |
| 2607.20536 | AppWorld-UL | 背景（用户交互） |
| 2603.04474 | Spark to Fire | 背景（多 agent 错误级联，非单 agent） |

**已核实全文的 5 篇**：2610.16725、2611.31586、2612.17171、2608.11772、2612.24421。其余为摘要级。
