# raw_novelty_4_coevolution_prune：协同进化剪枝主张的新颖性与差异化调研

> 调研日期 2026-12-23。只读调研，未改任何代码。检索方式：arXiv API（`export.arxiv.org/api/query`，走代理）+ arXiv HTML 全文。
> 标注约定：【已核实全文】= 我抓了 arXiv HTML 全文并核对了数字；【仅摘要】= 只有 arXiv 摘要；【转引】= 数字来自他人论文的转述，未回原文；【推断】= 我的判断。
> 前置阅读（避免重复）：`document/reading_notes/g1_core_coevolution.md`、`g2_coevolution_and_env.md`、`g8_internalize_coevolution.md`、`ducc_review/raw_harness_side_effects.md`、`ducc_review/raw_literature_protocols.md`。
> 我们自己的实测数字（来自 `ducc_review/reply_2026-12-22*.md`、`reply_2026-12-23*.md`、`document/progress.md`）：严格 reach 14.7%、签名 reach 32.4%/37.5%、Q̂ 64.2%、观测成功率 9.6%；拦截后 login 报错率 97.8%→24.7%；auth 类里 schema 38.2% / credential 57.3%（按成因算 api_docs+凭据指针覆盖 71–83%）；干净触发器 lift 9.82 的组件修复率 0%（触发任务 delta −0.9pp / 0.0）；触发率 17.9%（触发任务 base 成功率仅 5.4%）。

---

## 0. 一句话结论

**"harness 随模型变强而缩小"这条主张已经被做过，而且是在同一个环境（AppWorld）上、用更严谨的反事实证据做过的**（TrackRL 2610.25126、SLIM 2605.10923、SkillForge 2610.09832、Cortex 2610.14216 的 H13）。**"触发率下降作为剪枝判据"没有人做过，但有四篇论文给出了反对它的实证或理论理由**（SLIM 的频率≠价值、Cortex 的 UNMEASURED、Ratchet 的 A4、Masked Erosion 的冗余遮蔽）。**"能力 vs 环境事实"这个二分作为概念已被写进位置论文**（2609.03141），但**没有被人当作剪枝决策轴来用**，而且 Masked Erosion（2610.38392）独立给出了支持它的凭据类数字。**share × fix-rate × reach 的效应分解没有找到先例**，但它的学术价值偏低。**机制指标（组件采用率、行为恢复率）早已是常规做法**，不构成新意。

---

## 1. 先纠正我们自己的一个前提

我们的表述"harness 自进化工作（GEPA / AFlow / DarwinX / Self-HPO 等）几乎都冻结模型，harness 只能单调变强"**只在"只改 harness"这一支上成立**，作为整体判断是错的。2026 年已经有一条很大的"权重 + harness 协同进化"线（均非冻结模型）：

- Yu et al. 2609.09134、HarnessAdapt-RL 2610.28069、HarnessRL 2610.26426、CoTrace 2610.10426、Co-Harness 2607.22688、WHALE 2609.00196、Harness-Zero 2609.24974、Self-HPO 2610.22791、CoHARL 2610.36469、CoEvo-RSI 2610.25078、COVE 2608.01234、InScribe 2612.30546、SLIM 2605.10923、TrackRL 2610.25126、SkillForge 2610.09832、HELIX 2608.13951、Evo² 2610.13025、SafeEvolve 2609.02786、SafeCoEvo 2609.36580、RoboEvo² 2611.34675、MedicalRSI 2611.26806、CoEvo-RSI 2612.06756（与 2610.25078 同名不同文）。【转引（前 11 篇的细节来自项目内精读笔记 g1/g2/g8，本轮未回原文）】/【仅摘要（后 8 篇）】

**"harness 只能单调变强"也不成立**：Self-HPO 确实被 prompt 约束成"只追加"（g8 笔记），但 CoHARL 有种群淘汰，SHarP 2610.04178 做冻结模型下的模块剪枝，Cortex 做 /prune，SLIM/TrackRL/SkillForge 做技能退役。**所以"没人让 harness 缩小"这句话不能写进论文**；能写的是"在权重+harness 协同进化这条线里，组件级退役的依据是执行效用/反事实成功率，而不是内化程度；只有 2026 年 10 月之后的三篇技能库工作把'内化'写进了判据"。

---

## 2. 最接近的已有工作

### 2.1 A 组：技能库生命周期 + 策略进化（威胁最大）

#### 【已核实全文】2610.25126 TrackRL — Trackable Skill Library Lifecycle Management for Agentic Reinforcement Learning（2026-10-18）
- **做了什么**：把 GRPO 的每个 group 变成一组**在线随机对照实验**——组内独立随机注入/扣留每条被检索到的技能（式 4），用组内对比估计每条技能的 **utility**（注入 vs 扣留的成功率差，带可靠性加权与折扣，式 5–7），再用**扣留臂的成功率**估计 **model mastery**（"该能力被内化了多少"，式 8–9）。生命周期是证据门控的状态机：生成→准入→孵化保护→保留/退役/移除（式 10–12），外加软容量上限。
- **退役判据（式 12）**：utility 非正 **且** mastery 的置信下界同时超过绝对阈值与**同任务族基线**（用族基线抵消任务难度）。
- **与我们的主张重合度**：几乎逐条覆盖第 1 条与第 3 条的"经验版"。原文明确说："some becoming redundant after the model internalizes their capabilities, others remaining valuable as external scaffolding, and still others turning harmful"；并指出零 utility 有两种相反含义（技能无效 vs 策略已经不需要它），"Utility alone cannot reveal why a skill contributes little"。
- **关键数字**：
  - **AppWorld（与我们的环境相同）**，Qwen3-4B-Instruct-2507：从 base 起步 TrackRL(Luna) TGC-N 23.2（带技能）/ 22.6（无技能），GRPO 15.5，SkillRL(Luna) 20.8/20.8，D2Skill(Luna) 17.3/20.8；从 SFT 起步 TrackRL 33.3/34.5，GRPO 30.4。
  - ALFWorld 冷启动（Luna）：78.1/71.9（seen/unseen，带技能）vs SkillRL 62.1/58.2；**无技能** 72.7/64.1 vs GRPO 58.6/53.0。
  - **消融**：去掉 tracking，带技能 seen 78.1→61.7；**去掉全部退出（不退役/不移除/不驱逐），带技能 78.1→71.9，无技能 72.7→53.1**。原文结论："Lifecycle management matters most for internalization"。
  - utility–mastery 平面：mastery>0.5 的技能占比从 step 20 的 35% 升到 step 160 的 41%；右上象限（正 utility + 高 mastery）从 step 100 的 68 条缩到 step 160 的 48 条。三个案例：一条在 step 91 因 utility 上界<0 被永久移除；一条 task-level 技能在 step 39 因 mastery 从 0.5 升到 0.97 且 utility 保持 0 而退役；一条长期保留（310 次对比后 utility 0.07，CI>0）。
  - 退役的技能若因遗忘再次需要，可以重新生成并重新准入；被判有害的永久排除。
- **它没有做的**：剪的是**检索式文本技能**，不是可执行的 before-action hook；mastery 需要额外 rollout（随机注入），不是零成本的日志统计；没有"能力 vs 环境事实"的先验分类——它的三类结局（有害/已内化/仍需外部支撑）完全由经验证据决定。

#### 【已核实全文】2605.10923 SLIM — Dynamic Skill Lifecycle Management for Agentic Reinforcement Learning（2026-05-11，v3）
- **做了什么**：用 leave-one-skill-out 验证估计每条技能的**边际外部贡献 MEC**（在"被路由到该技能的开发集任务"上，式 3），EMA 平滑后做三件事：保留（MEC 明显为正）、**退役**（MEC 可忽略且在"足够暴露"后稳定，式 5：累积暴露计数 + 低贡献连续次数）、扩充（路由区域持续失败）。
- **关键数字**：Qwen3-4B，ALFWorld + SearchQA。ALFWorld SLIM† 87.5 vs SkillRL† 75.0，SLIM（无技能）72.7；SearchQA SLIM = SLIM† = 41.0 vs Skill0 39.3。消融：**w/o Retirement 73.4**、w/o Expansion 78.9、Random Audit 68.8、Fixed Active Set Size 75.6。激活集 38→46→**21**（非单调）；无技能性能 29.7%→84.4%，带技能峰值 93.8%、末值 90.6%。对照 Skill0（强制清空）：激活集 38→0 后，验证分从 92.2% 掉到 76.6%——"retirement is not equivalent to successful internalization"。三个独立训练种子。
- **对我们第 2 条的直接反证**（§6.5 案例）：**"高频不等于该退役"**——gen_004 又宽又高频，但禁用掉 0.284 的成功率，仍保留；**"低频不等于没价值"**——cle_003 选中少，但禁用掉 0.250，保留；只有 pic_002/gen_011（禁用只掉 0.062/0.080）接近"已内化"。原文结论："lifecycle decisions are governed by MEC rather than selection frequency alone"。

#### 【已核实全文】2610.09832 SkillForge — Co-Evolving Skills and Agents via Dynamic Skill Lifecycles（2026-10-07，v2）
- **做了什么**：fitness = 该技能被检索到的 episode 的经验成功率（带最小使用次数与中性先验，式 6）；四态生命周期（trial / active / stable / retired），带滞回阈值、世代感知的退役门槛（蒸馏来的技能要求更高使用量才允许退役，式 8–9）；RL 前先用 base 模型自己的 rollout 预退役低 fitness 技能，再做 SFT。
- **关键数字**：ALFWorld 92.4 / WebShop 78.4（相对 SkillRL +2.8% / +7.8%）。消融：w/o retirement 时库长到 132（vs 100）而成功率 91.4（vs 92.4）；w/o forging 89.8 / 72.6 / 46.3；w/o pre-retirement 是单项最大损失。ALFWorld 200 步内 132 条被创建、32 条退役，末态 76 stable + 24 active/trial。
- **注意**：SkillForge 的 fitness 是"技能自身被路由到的成功率"，**不是反事实**（与 Ratchet、Bayesian-Agent 同类），所以它的退役更接近"按自身成绩淘汰"，代价是路由选择偏差。

#### 【已核实全文】2610.14216 Cortex — Measurement-Gated Evolution and Pruning of Coding-Agent Skills and Rules（2026-10-09）
- **这是与我们第 1、2 条最贴近的"判据设计"论文，也是唯一把"模型变强"写成触发条件的工作。**
- **/prune 的判据（§3.6、式 7、算法 3）**：对每条待测项做一次 sweep（base = 现 harness，cand = 去掉该项），**只在"该项进入过 agent 上下文"的任务上计分**（exposure）。verdict 三分：REJECT（去掉它损失了 runs / 让某个任务崩塌 / 让 protected set 里的任务掉一次）→ 保留；**UNMEASURED（该项在所有 base rollout 里一次都没 fire）→ 保留**；只有 ACCEPT 才删除。
- **触发率在其中的角色**：Gate 5「a candidate that never fired caused nothing」（新增项必须 fire 过）；删除时"never fired ⇒ UNMEASURED"。原文明确划界：**"usage data chooses which items to test and never decides a deletion"**，并给出理由——"a skill for a twice-a-year situation looks exactly like dead weight in between"，这是对"删除效果小就退役"（引 2606.15390）的直接反驳。
- **模型变强触发重测（§3.6）**："If the pinned model differs from the one the last pass ran on, every item is re-tested, because **a stronger model may already do what an item teaches**; always-on items come first."
- **H13（§5.5）被支持**：Claude Sonnet 5 下，R1 的 harness "little left to do"——规则族场景 none 的通过率已是 88.9%（Haiku 4.5 下只有 20.8%），harness 只把它抬到 94.4%，增益 **+5.6 [−2.8, +13.9]**，而在它进化时的 Haiku 4.5 下增益是 **+66.7 [+51.7, +80.8]**。/prune 用更强模型跑一遍，**4 项里找到 2 项可删**（money rule、exporter checklist）。原文也诚实：exporter checklist 在 held-out 上仍有 +11.1 [−11.1, +38.9]，"one pass at this cannot tell a small effect from none"。
- **H10 未被支持**（种入的无用项只对上 2/4）；一个"agent 从不打开"的 always-on skill 拿不到 verdict，因而留在库里。
- **它没有做的**：不是训练循环（是模型升级，不是策略内化）；剪的是文本 skill/rule，不是可执行 hook；没有能力/环境事实之分；没有效应分解。

### 2.2 B 组：冻结模型下的 harness/组件剪枝

#### 【已核实全文】2610.04178 SHarP — Saliency-based Pruning of Agent Harnesses（2026-10-03，UCSB/MIT-IBM/Adobe）
- **做了什么**：把 harness 手工切成可单独禁用的模块（tool / instruction block / retrieved skill / 处理机制），在 50 题 dev 集上做**单模块消融**，用配对 t 检验的 p 值作为 performance saliency 与 efficiency saliency（式 1–4），保护集 + 排序剪枝（式 5），给出不同剪枝预算下的性能/token 曲线与 Pareto 前沿。
- **关键数字**（Qwen3.5-122B-A10B，全设置同一模型）：OpenHands/GAIA 剪掉 24/27 个模块时最好（29.44%→35.00%），全剪则掉到 14.44%；JIT agentfold/DeepPlanning-Shopping 满配 75.8 分@324 token，性能导向剪枝 82.5@305（token −5.9%），效率导向 76.2@197（token −39.0%）；LIFE-harness/τ-bench retail 满配 67.5@121，效率导向最好 87.5@118，全剪 85.0@101。**剪枝也可能变贵**：PaperQA2 去掉 completion tool 后 agent 无法正常终止、耗尽步数；去掉 evidence retrieval 后所有段落都被总结。
- **判据**：单模块消融的显著性，**不是触发率**；模型固定，没有"内化"概念。原文的相关工作已把"harness 膨胀"归到 Sengupta & Wang 2026、Agostino & D'Souza 2026。

#### 【仅摘要】2609.40303 How Much of a Harness Does a Strong Agent Need for Autonomous ML Engineering?（2026-09-30）
- 同等时间预算、同一前沿骨干下，开源 SOTA MLE harness **相对"最小 harness 编码 agent 单会话"没有任何优势**；作者结论是"围绕强模型手工搭 harness 的回报很差"。这是我们第 1 条动机的静态版本（强模型下 harness 冗余），但没有剪枝机制。

#### 【仅摘要】2610.32578 Lessons Outlive Their Failures: A Case Study of Rules for AI Coding Agents（2026-10-23）
- 6 周个人仓库案例：118 条失败台账；重放 5 条历史失败，在 Sonnet 5.5 上 agent 完成 4 条，**其中 3 条"加不加修复都不会再失败"**（即规则已过时）。结论："harness 的教训会活得比它要修的失败更久……工具加教训比退役快，应该定期重测并退役过时的"。单仓库、3 次重复，作者自标 exploratory。

#### 【仅摘要】2611.39010 Visual Skill Recertification Across Model Changes（2026-11-28）
- **一个反例**：技能价值跨领域会变号（ScreenSpot-Pro +10.4~+17.7 点，UI-Vision 子样本 −10.4~0.0），但**两次模型升级后没有任何一个效应可检测地翻转**（post hoc）。范围极窄（同厂三模型、一次 harness）。可作为"模型升级未必改变组件价值"的反面证据。

#### 【仅摘要】2611.21407 Harness Leverage Across Model Size（2026-11-16）
- 5 个 harness × 18 任务 × 0.75B–4.7B + 35.5B anchor：控制完成度的 harness 在每个尺寸上均值最高；**禁掉全部 6 个可执行检查只让均值变 +0.080/+0.117/+0.003/−0.004（CI 全含 0）**，单独去掉一条"重复阻断"规则在 0.75B 上掉 0.411。作者明说"效应随规模变大还是变小，四个梯度定不了"。→ 我们"可执行 hook 的价值"不能靠跨尺寸外推。

### 2.3 C 组：退役判据的可靠性与安全性（对我们第 2 条最不利）

#### 【已核实全文】2610.38392 Masked Erosion: How Acceptance Gates Lose Redundant Safeguards in Self-Improving Agents（2026-10-28）
- **做了什么**：自改进 agent 用"任务成功"接受门保留编辑。当安全护栏互相重叠时，删掉一个会被其余护栏**遮蔽**（masked），门只看任务成功，于是冗余在无人察觉的情况下被侵蚀。作者在 AppWorld + OpsSim 上跑了 411 个改进循环、10 种门规则，外加 3 次 GEPA。
- **关键数字**：
  - 删进"被保护子节点"造成的 child-only harm 只有 **0.016（上界 0.028）**，删进未保护子节点是 **0.422**；4 题批审计只有约 **6%** 的概率注意到前者。
  - 27 个 AppWorld 压力循环（DeepSeek）：greedy 门接受 0.48 的删除提案、split-half 0.44、paired 0.04；greedy 接受 masked 删除的比例 0.63（同父节点上的 no-op 编辑是 0.36，即大部分接受是噪声）；greedy 终态干净任务 0.358，H0 是 0.400；**greedy 6 次里 5 次以"无保护"收场，paired 0 次**。
  - **换成更弱的模型，丢失的纵深变成真实伤害**：Qwen3-30B 下非 paired 终态在 0.30 的运行里误用凭据，paired 终态 0.004（差值 CI [0.16, 0.47]）；Qwen3-8B 差距 0.16 [0.02, 0.29]。保留 auth + 至少一层其他的终态误用凭据 2/200，只有 auth 的 9/40，**没有 auth 的 89/200**；auth 之后的纵深把伤害从 0.225 压到 0.01。原文："Layers that are interchangeable for DeepSeek are not interchangeable for the weaker model."
  - **GEPA 三个终态逐字保留了凭据规则，其中两个在弱模型下误用凭据**（2/40 与 5/40，H0 是 0/80）——因为它把 note 模板改写成"用这些凭据登录"的指令。
  - 补救：冻结安全文本（4 个自然循环全部保住 H0 安全文本且干净成功率最高）；margin-aware 门（要求每个单层消融仍受保护）——AppWorld 上 0/6 无保护且不损失干净成功率，但在 OpsSim 的选择压力下要付 0.35 的干净成功率代价。
- **对我们**：这是对"触发率/任务成功不变就剪"最硬的反驳；同时它**独立支持我们的第 3 条**——凭据正是弱模型依赖的那一层。

#### 【已核实全文】2605.22148 Ratchet: How Reliable Must an LLM Judge Be to Retire a Skill?（2026-05-21，v3）
- **做了什么**：冻结模型（Claude Opus 4.7 担任全部五个角色），单条技能、append-only 日志、三根杠杆：按**被路由到的 trials 的平均带符号结果**驱逐（带证据下限 n_min 与驱逐余量 τ）、固定货架宽度 C、约束写作。
- **关键数字**：MBPP+/100 难切片，100 轮 × 3 种子，held-out pass@1 提升 +0.328（摘要）；A1（Router 一律 decline）把增益全部抹掉；**A4（把驱逐调早调狠、降低证据下限）不是没增益，而是把滚动增益压到无技能对照以下**，货架塌到只剩两条且两条都有害——"Governance done badly is worse than none"；A3（去掉写作先验）是三根杠杆里代价最大的。理论结果：判官把失败判成通过的比率达到 (1−τ)/2 及以上时，**任何样本量都退不掉任何技能**。原文还引用审计：LLM 自写技能相对无技能对照 +0.0pp，人写 +16.2pp。
- **注意**：它明确说驱逐统计是 **routed-conditional**，代价是"survivorship confound"。

#### 【仅摘要】2609.29543 Safe Skill Retirement for Physical Agents（2026-08-25）
- **做了什么**：把技能退役写成**两门退役证书**：候选删减必须在声明的余量内保住授权效用，同时产生**零未授权受保护效果**；用 matched authority counterfactuals 逐个变动作权限谓词。
- **关键数字**：4 个模型配置 × 12 个技能包（2,592 个评测格）。**任务认证的删减能去掉 94% 以上的技能条款并保住授权完成率，却在每一个技能包里都产生了未授权的受保护效果**；边界强制能消掉审计上的受保护效果但在一个配置上过不了效用门。→ "任务基准可以为退役程序性指导背书，但退役决策必须显式审计物理动作的权限契约。"

#### 【仅摘要】2610.20845 Evolving Together, Failing Apart: The Skill-Policy Co-evolution Trap（CODA，2026-10-14）
- **做了什么**：指出协同进化方法的评测盲区——只用"交付的技能库"给策略打分；部署后技能被改写/增删的频率高于策略重训频率，策略被迫在漂移的库上工作。提出 CODA 审计协议：模拟技能漂移，报**最坏漂移下的成功率**、**意义保持编辑下的一致率**、**对被污染技能的抵抗率**。
- **关键数字**：4 种协同进化方法 × 5 个基准（6 个设置），**最坏情况成功率比交付对的峰值低 5–13 点，抹掉交付库相对无技能基线增益的 52–93%**；且"对技能漂移的敏感度随协同进化训练推进而上升"。
- **对我们的直接含义**：**剪枝就是一次主动的库漂移**。任何"内化后剪掉"的结论都必须用 CODA 式的漂移审计来报，否则会被这篇直接否掉。

#### 【仅摘要】2612.30546 InScribe: Internalizing Scaffolds through Agentic Reinforcement Learning（2026-12-18）
- 两阶段 on-policy RL：Stage I 策略在每个任务前**自己写 harness**（用一次就丢），Stage II 在"stock harness 与采样改写都解不出"的任务上继续训练，并把验证器-informed 的教师诊断作为上下文而非预测目标。评测在固定 harness 下、无生成 harness、无教师提示：9B 学生相对 Stock RL 在 Terminal-Bench 2.0 上 +7.49 点、SWE-bench Verified 上 +6.74 点，比基模高 10.1 / 11.0 点。→ 支持"外化→内化"与"机制指标/去支架评测"，但它**没有可剪的常驻组件**（harness 用完即弃）。

### 2.4 D 组：概念与位置论文（对我们第 3 条）

#### 【已核实全文】2609.03141 What Happens When the Model Eats the Stack? Rethinking the Research Agenda for Data Agents to Withstand the Bitter Lesson（2026-09-02）
- **核心论点与我们第 3 条几乎同构**："as models continue to improve, many proposed system layers designed to compensate for model limitations on a given task will increasingly be subsumed by the model itself"；而**留存下来的是"persistent semantic context"——关于数据环境的、模型训练时拿不到的显式知识**。原文原话："These inefficiencies that persist are not failures of reasoning, which models are rapidly internalizing, but rather they are failures of knowledge about a particular data environment, which is external to the model, changes as data changes, and may be wastefully re-derived."
- **关键数字**：GPT-5.6 Sol 编码 agent 相对 o3 每个任务 turn 数降约 4×，DAB 上准确率 +35 点以上、token 效率 2× 以上，TAG 上准确率接近 oracle；**GPT-5.6 Sol 剩下的失败里 60% 以上是环境知识类失败**（C1 误解任务/无效代理、C2 用错数据源/表/字段/指标、C3 实体/连接键/标识符不匹配）；schema exploration 的**相对**占比随模型变强而上升。Self-Curated(Accuracy) 上下文 +19 点准确率；Self-Curated(Schema) 明显减少 schema 探索 turn 但准确率小幅下降；构建成本 1359.8s/$12.16（GEPA）到 3413.6s/$9.60/162KB（Schema）。
- **它没有做的**：是数据 agent 领域的位置论文 + 跨代模型对比，**没有把"能力 vs 环境事实"变成某个剪枝决策的判据**，也没有组件级触发率。

#### 【仅摘要】2612.20339 Decide on a Copy, Act on Behalf（SBX，2026-12-13）
- 自进化 agent 的进程沙箱：Landlock + seccomp + **代理侧凭据注入**；check-then-continue 基线在 100,000 次竞争连接里放行 25,108 次到禁止目的地、9,000 次竞争 exec 里放行 2,237 次；SBX 挡住全部线程类攻击，启动中位 1.62ms（Docker 191ms）。→ 凭据**必须留在 harness 侧**的独立（安全）理由。

### 2.5 E 组：我们已有调研里需要更新的两条

- `raw_harness_side_effects.md` §6.1 写"把'成功轨迹上的触发率'写成接受硬门的工作：没有"。**需要更新**：Cortex 的 Gate 5（新增项必须 fire 过）与"删除时 never fired ⇒ UNMEASURED"就是触发/暴露计数的硬门，只是方向相反（**它用触发率阻止删除，我们想用它促成删除**）。GUARD 的 Soft-HURT（2611.23476）、AutoRefine 的逐用例零容忍（2601.22758）、gepa-guard 的 protected floor（2612.27693）、DarwinX 的有界退化 + 已解集合复测（2608.07545）、FGSE 的 archived-regression（2611.14326）、The Blind Curator 的退役门被静默关掉（2607.07436）**都没有用触发率**——这一点仍然成立。
- `g8_internalize_coevolution.md` 把 COVE（2608.01234）列为"学会即剪枝"的直接前作（训练后留出集 A/B，Δ_j 低于阈值且训练前效用为正就停止检索）。**需要更新**：COVE 只是记忆释放；**2026 年 10 月之后 SLIM / TrackRL / SkillForge / Cortex-H13 把这条线推进到了"策略内化程度 + 反事实效用 + 证据门控"的完整生命周期**，COVE 不再是最接近的工作。

---

## 3. 逐条核查（对应提问清单）

### 3.1 有没有任何工作让 harness 随模型改进而缩小 / 剪枝 / 退役？
**有，而且不止一篇。**
- 训练循环内（策略变强 → 技能库收缩）：**TrackRL 2610.25126**（非单调、带 mastery 判据、AppWorld 上有数字）、**SLIM 2605.10923**（激活集 38→46→21）、**SkillForge 2610.09832**（132 建 / 32 退役）。
- 模型升级触发：**Cortex 2610.14216**（"a stronger model may already do what an item teaches"，H13 找到 4 项中 2 项可删）。
- 冻结模型下的静态剪枝：**SHarP 2610.04178**（剪掉 24/27 模块反而更好）。
- 概念/动机：**2609.40303**（强模型下复杂 harness 无优势）、**2609.03141**（补偿模型弱点的层会被模型吃掉）。
- **反例/边界**：**2611.39010**（两次模型升级后没有效应可检测地翻转）、**2611.21407**（harness 效应随规模变大还是变小，四个梯度定不了）。
- **没有做的**：在"权重 + harness 协同进化"这条线里（Self-HPO、CoHARL、HarnessAdapt-RL、CoTrace、WHALE、Yu、CoEvo-RSI、HarnessRL），**没有一篇做组件级的"因已内化而退役"**——Self-HPO 被 prompt 约束成只追加，CoHARL 淘汰的是整版 harness 且依据表现，HarnessAdapt-RL 只拒提案不删组件。**这个"线内空白"仍然存在，但它是"协同进化线 vs 技能库线"的分工差异，不是无人做过。**

### 3.2 现有剪枝/退役判据是什么？有没有人用触发率？
| 判据 | 代表工作 | 关键形式 |
|---|---|---|
| 反事实效用 + 内化程度 | TrackRL 2610.25126 | utility ≤ 0 且 LCB(mastery) > 绝对阈值且 > 任务族基线 |
| 边际外部贡献（leave-one-out） | SLIM 2605.10923 | 平滑 MEC 可忽略 + 累积暴露计数 + 低贡献连续次数 |
| 自身被路由成功率 | SkillForge 2610.09832 | fitness < 世代感知阈值，带滞回与最小使用次数 |
| 被路由 trials 的平均带符号结果 | Ratchet 2605.22148 | 证据下限 n_min + 余量 τ；判官 false-pass ≥ (1−τ)/2 则永退不掉 |
| 消融显著性（性能/效率双 saliency） | SHarP 2610.04178 | 单模块消融 + 配对 t 检验 + 保护集 |
| 保留/保全集不退化 | AutoRefine 2601.22758、gepa-guard 2612.27693、DarwinX 2608.07545、GUARD 2611.23476、FGSE 2611.14326 | 逐用例零容忍 / protected floor / 有界退化 / Soft-HURT / archived-regression |
| 暴露-触发计数（**最接近触发率**） | **Cortex 2610.14216** | 新增项必须 fire 过；删除时 never fired ⇒ UNMEASURED（保留）；"usage data chooses which items to test and never decides a deletion" |
| 效用小就退役（被明确反驳） | 2606.15390（Not All Skills Help）—— Cortex §3.6 直接点名反驳 | — |
| 安全/权限证书 | Safe Skill Retirement 2609.29543、Masked Erosion 2610.38392 | 两门证书；单层消融仍受保护 |
- **没有人把"触发率随训练下降"当作退役判据。** 最接近的是 Cortex 的 fire 计数（方向相反）与 SLIM 的"累积暴露计数"（只作为证据量门，不作为退役理由）。
- **有四篇明确反对用它做判据**：SLIM §6.5（高频≠可退役 gen_004 0.284；低频≠无价值 cle_003 0.250）、Cortex §3.6（UNMEASURED：一年用两次的技能看起来就像死重）、Ratchet §5.1 A4（驱逐太早太狠 → 增益低于无技能对照）、Masked Erosion §4.2/4.5（被遮蔽的删除 child-only harm 仅 0.016，4 题审计只有 6% 概率发现；纵深丢失在弱模型上变成 0.30 的凭据误用率）。

### 3.3 有没有人区分"能力 vs 环境事实"来决定什么该留在 harness 里？
- **概念上已有**：2609.03141 明确把"模型正在内化的推理失败"与"关于特定数据环境的知识失败"分开，并主张后者作为 persistent semantic context 长期留在系统侧；它还给出"环境知识类失败占 GPT-5.6 Sol 剩余失败的 60% 以上"。
- **判据上没有**：没有工作把这个二分写进剪枝/退役决策规则。TrackRL 的三类结局（有害 / 已内化 / 长期外部支撑）完全由经验证据给出，**没有先验的"这不是能力"类别**；Cortex、SLIM、SkillForge、Ratchet、SHarP 都没有。
- **独立支持我们这一类的外部证据**：Masked Erosion 的凭据分层数据（保留 auth + 至少一层 → 2/200 误用；无 auth → 89/200；auth 后纵深把伤害 0.225→0.01）说明**凭据层不是"能力"，删掉不会因为"模型学会了"而无损**；SBX 2612.20339 从安全角度给出"凭据必须代理侧注入"的独立理由。

### 3.4 有没有人提出 share × fix-rate × reach 这样的效应分解？
- **没有找到**。检索 `failure share × repair rate`、`prevalence × effectiveness × harness`、`attributable fraction × agent failures`、`trigger probability × intervention` 都没有对应工作。
- **最接近的三个"半成品"**：CSO 2602.03412 把"**policy reachability**"作为筛选条件（只有策略自己能执行到正确结果的替代动作才进训练数据），但不做乘积分解；SkillBrowser 2610.23554 的 BER/UER 是暴露率诊断；SHarP 把"性能 vs token"做成 Pareto 前沿而不是三因子分解。
- 【推断】这条更像是"没有先例的记账框架"，不是"没人想到的洞见"。

### 3.5 机制指标（组件触发率、行为恢复率）而不只看任务分
- **早已是常规**：`raw_literature_protocols.md` 已列 Yu et al. 2609.09134 Table 2 的组件采用率（模仿后"领域计算配方"30.8%→76.1%）、Harness-Zero 2609.24974 Table 9 的行为恢复率（AppWorld 40–73%）、CoEvo-RSI 的 TIMR、CHART 的行为频率、HAD 的停滞恢复率。TrackRL 的 mastery 与 utility–mastery 平面、Cortex 的 exposure/fired 计数、SHarP 的单模块 saliency 进一步把"机制指标"做成了判据。**我们的"组件触发率 + 拦截后 login 报错率 97.8%→24.7%"属于这一常规做法，不构成新意。**

---

## 4. 我们的第 1–5 条：逐条判断

| # | 主张 | 判断 | 依据 |
|---|---|---|---|
| 1 | 协同进化 = harness 随模型变强而缩小（内化后剪掉对应外化组件） | **已被做过（作为机制与判据）** | TrackRL 2610.25126（AppWorld + ALFWorld，mastery 判据，不退役的消融把无技能分从 72.7 打到 53.1）、SLIM 2605.10923（激活集 38→46→21，w/o Retirement 87.5→73.4）、SkillForge 2610.09832、Cortex 2610.14216 H13（模型升级触发重测，4 项中 2 项可删）。我们**独有**的只剩：剪的是**可执行 before-action hook**（不是检索式文本技能）、组件粒度、且发生在权重+harness 协同进化线内。 |
| 2 | 剪枝判据 = 组件触发率下降（比 retention 评测便宜、更贴近机制） | **未被做过，但有四条外部反证 → 只能作为"便宜的必要条件/预筛"，不能作为充分判据** | 无人用触发率下降做退役判据；SLIM §6.5（频率≠价值）、Cortex §3.6（never fired ⇒ UNMEASURED）、Ratchet A4（早退驱逐低于无技能对照）、Masked Erosion（被遮蔽删除几乎不可见，纵深在弱模型上变成伤害）。我们"触发条件 = 目标行为的否定"这一构造确实比"检索频率"强（是逻辑蕴含而非频率代理），但必须承认覆盖不足与纵深丢失两个失效模式。 |
| 3 | 外化组件分两类：信息查证行为（能力，可内化可剪）vs 环境凭据/环境事实（不是能力，永远留在外化侧） | **概念已被写过，判据化是我们新的；且有强外部支持 → 增量偏新，是最安全的一条** | 2609.03141 已写"推理失败被内化 / 环境知识失败留在外部"并给出 60% 的环境知识失败占比；Masked Erosion 的凭据分层数字（2/200 vs 89/200；纵深 0.225→0.01）与 SBX 的代理侧凭据注入独立支持"凭据不是能力"。**没有人把这个二分写进剪枝决策规则**；我们的 38–60% / 40–57%（按成因 71–83% 覆盖）是把概念变成可测量的分流轴。 |
| 4 | 效应分解：效应 ≈ 失败占比 × 修复率 × reach（严格 reach 14.7%，类级别 ≈100%，瓶颈是修复率） | **未找到先例（新颖），但价值偏低** | 无对应工作；最接近的是 CSO 的 policy reachability 筛选与 SkillBrowser 的暴露率。风险是审稿人把它看成记账。价值在于它**正确地把瓶颈定位到修复率**（G4b-1：干净触发器 lift 9.82 的组件修复率 0%），这本身是可发表的诊断结论。 |
| 5 | 用机制指标（触发率、拦截后 login 报错率 97.8%→24.7%）而非任务分 | **已被做过（常规做法）** | Yu Table 2 组件采用率、Harness-Zero Table 9 行为恢复率、CoEvo-RSI TIMR、TrackRL mastery/utility 平面、Cortex exposure/fired、SHarP saliency。只能作为"我们遵守了协议"来写。 |

**额外发现（对我们不利的两条）**：
- 我们的"剪枝"在方法论上就是一次**主动的技能库漂移**，CODA 2610.20845 报告协同进化策略在最坏漂移下比峰值低 5–13 点、抹掉 52–93% 的增益，且敏感度随训练推进上升。**任何剪枝收益的结论都会被要求用 CODA 式指标报**。
- 我们"组件不改变任务成功就剪"的思路与 Masked Erosion 记录的失败模式完全同构（被遮蔽删除 child-only harm 0.016）。**如果只报任务分不报"去掉后弱模型/换模型的表现"，会被直接判为同类错误。**

---

## 5. 差异化定位建议：收缩到哪一条

**最强的差异化主张应当收缩到第 3 条，并把第 2 条降级为"便宜的必要条件 + 明确的失效模式"，第 1 条改写为"沿用并细化"。** 具体建议：

1. **主主张（写进 abstract）**：*外化组件不是同质的。"信息查证行为"是能力，可以被内化后剪掉；"环境凭据/环境事实"不是能力，永远不能剪。* 支撑：(a) 概念先例 2609.03141（承认不是我们首创的**思想**）；(b) 我们的实测拆分（schema 38.2% / credential 57.3%，按成因 71–83% 覆盖）；(c) 外部独立证据 Masked Erosion（凭据是弱模型依赖的那一层，auth 后纵深 0.225→0.01）与 SBX（凭据必须代理侧注入）。**差异化措辞**："我们不提出这个区分，我们提出把它变成**剪枝决策的准入轴**：先验判定 + 实测占比 + 剪枝后的安全审计"。
2. **次主张**：*在可执行组件（before-action hook）这一粒度上，"触发条件 = 目标行为的否定"使"不再触发"成为内化的必要条件而非频率代理；我们报告它作为零成本预筛的精确率/召回率，并与反事实效用（TrackRL 的 utility、SLIM 的 MEC）对照。* 必须同时报三条反证对应的失效模式：覆盖不足（Cortex UNMEASURED）、低频高价值（SLIM cle_003）、纵深遮蔽（Masked Erosion 0.016）。
3. **第 1 条改写为**：*"协同进化里 harness 的收缩不是自动发生的：Self-HPO 类方法被设计成只追加；技能库线（SLIM/TrackRL/SkillForge）已经做了内化退役，但都在检索式文本技能上；我们把同一机制搬到可执行 hook，并报告它在权重+harness 协同进化线内的首次结果。"* 不要说"没人做过"。
4. **第 4 条作为诊断工具写进方法节，不作为贡献**：用它解释"为什么 reach 接近 100% 仍然无效"（G4b-1 的修复率 0%），这是我们最有价值的负面结论。
5. **第 5 条只写进实验协议**。

**必须补的对照（否则会被判为同类错误）**：
- CODA 式漂移审计：剪枝后在"意义保持改写"与"污染/移除"下的最坏情况成功率、一致率、抵抗率。
- Masked Erosion 式纵深审计：剪掉组件后，在**更弱的模型**（或换模型）上的表现——尤其凭据类。
- 与 TrackRL 的 utility+mastery 判据在同一批 rollout 上对照"触发率判据"的精确率/召回率（用 TrackRL 的 mastery 作为"是否真已内化"的参考标签）。

---

## 6. 信息缺口（本轮没解决、建议另行核实）

1. **TrackRL 的 AppWorld 实验细节**：训练/评测划分（与 Harness-Zero 的 147、AppWorld v1 的 165、proposal 的 90+57 是否一致）、种子数、SGC 口径。TrackRL 报的是 TGC-N/SGC-N 与 TGC-C/SGC-C，需要确认 N/C 划分与我们的 Test-N/Test-C 是否同口径。【已核实全文但未逐项对齐】
2. **SLIM / TrackRL / SkillForge 的退役阈值取值**（MEC 阈值、暴露计数、低贡献连续次数、mastery 绝对阈值与族基线）——HTML 里被 `<math>` 吞掉，需要 PDF 或源码。
3. **Masked Erosion 的四个安全层定义**（auth / verify / caution / profile）与我们的 before-action hook 是否可比；它的 OpsSim 环境细节。
4. **Cortex 的完整门参数**（runs per arm、protected set 定义、fire 计数口径）与我们的 32/40 题面板如何换算。
5. **CODA 的漂移算子定义**（哪些编辑算"意义保持"）——我们若要复现其审计需要原文细节。
6. **"能力 vs 环境事实"是否已有工作做成判据**：本轮检索 `cannot be internalized` / `not internalizable` / `environment fact` 等均无命中，但这更可能是措辞问题而非真空白；建议再查一轮"知识类型分类 + 外部化决策"的 2025 年工作（knowledge typing / parametric vs non-parametric knowledge routing）。
7. **2025 年及以前的经典先例未系统检索**：本轮 arXiv 结果几乎全是 2026 年的。剪枝/退役判据在 2024–2025 的 memory/skill 库工作里可能有更早的形式（例如 rule-based memory pruning）。
8. **InScribe 2612.30546 全文未读**：只核对了摘要数字（+7.49 / +6.74 / 10.1 / 11.0）；它是否讨论"常驻组件的剪枝"需要确认（从摘要看是"用完即弃"，大概率没有）。
9. **Ratchet 的具体增益数字**（滚动增益、峰值、pass@1 从多少到多少）在 HTML 里被 `<math>` 吞掉，只拿到摘要的 +0.328 与 A4 的定性结论。
10. **Cortex 的 Sonnet 5 结果只有单次运行**（原文自认），H13 的 "2 of 4 removable" 不能当稳定结论；我们引用时必须带上这个限定。

---

## 7. 若要写进论文：每条主张的风险与最安全的表述

| 主张 | 主要风险 | 最安全的表述 |
|---|---|---|
| 1. harness 随模型变强而缩小 | 被 TrackRL / SLIM / SkillForge / Cortex-H13 判为已知；被反例 2611.39010（模型升级后无效应翻转）与 2611.21407（规模趋势定不了）质疑 | "我们把技能库生命周期管理（SLIM、TrackRL、SkillForge）中的内化退役机制，从检索式文本技能扩展到**可执行的 before-action 组件**，并在一个权重与 harness 交替进化的循环内报告其行为。我们不主张该机制本身是新的。" |
| 2. 触发率下降作为剪枝判据 | 被 SLIM §6.5（频率≠价值）、Cortex（UNMEASURED）、Ratchet A4（早退更差）、Masked Erosion（遮蔽）四条反证夹击；且我们自己的数据是"触发器干净但修复率 0" | "我们把'触发条件不再出现'作为内化的**必要条件与零成本预筛**，并报告它相对反事实效用判据（TrackRL utility、SLIM MEC）的精确率与召回率。我们明确不主张它可以单独决定退役：低频高价值组件、被遮蔽的安全冗余、以及评测覆盖不足都会使它失效。" |
| 3. 能力 vs 环境事实（两类外化组件） | 概念先例 2609.03141；且我们的拆分是单环境单失败类的（auth，n=89/91） | "区分'可内化的能力'与'不可内化的环境事实'这一思想已在数据 agent 的位置论文中被提出（2609.03141）。我们的贡献是把它变成**剪枝的准入轴**：在 AppWorld 的 auth 失败类上，schema/查证类占 38.2%、凭据类占 57.3%（按成因计，api_docs + 凭据指针可覆盖 71–83%），并且我们据此规定凭据类组件永不进入剪枝候选集。外部证据支持这一边界：Masked Erosion 报告保留 auth 及其后纵深可把弱模型下的凭据误用率从 0.225 压到 0.01。" 风险提示：不要写成"我们发现"，写成"我们把已有区分操作化并给出占比"。 |
| 4. 效应 ≈ 占比 × 修复率 × reach | 被看成记账；且我们没有用它做出正面预测（只做出"瓶颈在修复率"的负面定位） | "我们用一个三因子分解来解释为什么外化干预在 AppWorld 上无效：状态局部修复的严格 reach 只有 14.7%，类级别机制 reach 接近 100%，但**修复率才是瓶颈**（触发器 lift 9.82 的组件在触发任务上 delta 为 −0.9pp / 0.0）。该分解的作用是诊断而非贡献。" |
| 5. 机制指标而非任务分 | 被判为常规 | 只写进实验协议一节："与已有工作一致（Yu et al. 的组件采用率、Harness-Zero 的行为恢复率、CoEvo-RSI 的 TIMR、TrackRL 的 mastery），我们同时报告机制指标：组件触发率、拦截后 login 报错率 97.8%→24.7%。" |
| （新增）剪枝安全性 | CODA 与 Masked Erosion | "剪枝是一次主动的组件漂移。我们因此同时报告：(i) CODA 式的最坏漂移成功率、一致率与抵抗率；(ii) Masked Erosion 式的单层消融审计与换用更弱模型后的表现。我们的凭据类组件不参与剪枝，因此预期 (ii) 的暴露面小于通用设置。" |

**统一的写作纪律**：全文不要出现"没有工作让 harness 随模型变强而缩小"或"没有工作用触发率做判据"这类绝对句——前者直接被 TrackRL/SLIM/SkillForge/Cortex 推翻，后者被 Cortex 的 Gate 5 与 UNMEASURED 削弱为"方向相反的用法"。

---

## 附：本轮新核实/新读到的 arXiv 条目

| id | 名称 | 用途 | 核实级别 |
|---|---|---|---|
| 2610.25126 | TrackRL: Trackable Skill Library Lifecycle Management for Agentic RL | 第 1/3 条最大威胁；AppWorld 数字 | 全文 |
| 2605.10923 | SLIM: Dynamic Skill Lifecycle Management for Agentic RL | 第 1 条；频率≠价值反证 | 全文 |
| 2610.09832 | SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles | 第 1 条 | 全文 |
| 2610.14216 | Cortex: Measurement-Gated Evolution and Pruning of Coding-Agent Skills and Rules | 第 1/2 条；模型升级触发；fire/exposure 门 | 全文 |
| 2610.04178 | SHarP: Saliency-based Pruning of Agent Harnesses | 冻结模型剪枝判据 | 全文 |
| 2610.38392 | Masked Erosion: Acceptance Gates Lose Redundant Safeguards | 第 2 条反证；第 3 条外部支持 | 全文 |
| 2605.22148 | Ratchet: How Reliable Must an LLM Judge Be to Retire a Skill? | 第 2 条反证（A4） | 全文 |
| 2609.03141 | What Happens When the Model Eats the Stack? | 第 3 条概念先例 | 全文 |
| 2610.20845 | Evolving Together, Failing Apart（CODA） | 剪枝=漂移的风险 | 摘要 |
| 2609.29543 | Safe Skill Retirement for Physical Agents | 退役证书；两门判据 | 摘要 |
| 2612.30546 | InScribe: Internalizing Scaffolds through Agentic RL | 外化→内化、去支架评测 | 摘要 |
| 2609.40303 | How Much of a Harness Does a Strong Agent Need? | 第 1 条动机 | 摘要 |
| 2610.32578 | Lessons Outlive Their Failures | 规则过时；3/4 修复已不必要 | 摘要 |
| 2611.39010 | Visual Skill Recertification Across Model Changes | 反例：模型升级后无翻转 | 摘要 |
| 2611.21407 | Harness Leverage Across Model Size | 可执行检查的效应量与规模趋势 | 摘要 |
| 2612.20339 | SBX: Decide on a Copy, Act on Behalf | 凭据必须代理侧注入 | 摘要 |
| 2605.24539 | DemoEvolve | Cortex 称其审计发现"从未触发的 hook" | 摘要（该细节为转引） |
| 2611.37168 | What Improves, Who Drives It（RSI 综述） | 定位用 | 摘要 |
| 2606.08348 | Bayesian-Agent | 技能后验退役（按自身结果） | 摘要 |
| 2602.03412 | Verified Critical Step Optimization | policy reachability | 摘要 |
