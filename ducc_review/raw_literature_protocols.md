<!-- subagent raw, 2026-12-18T06:45:29.101Z -->

后训练配方不同）、SFT 只有 3 个点。笔记补充：决定性步只在成功轨迹和单调累积状态（代码补丁）上有定义；它是"完成步"不是"出错步"；论文目标是给 checkpoint 排序，不涉及训练数据构造。

## 26. Scaffold Separations（2610.27157，g9）

1. **环境/规模**：合成任务 Dyck（长度 64，4 种括号）与 5×5 Sokoban；模 11 算术；另用 Qwen3-1.7B + Branching 树形聚合 harness 在 DAPO-Math-17k 上做 LoRA 蒸馏；QED-Nano 4B 上测不同树形状。**各任务规模笔记未记录**。
2. **学生**：可控实验用 2 层 transformer（约 0.68M 参数），尺寸扫描 0.10M–11.5M；Qwen3-1.7B LoRA 蒸馏成单次 rollout；QED-Nano 4B。
3. **臂/消融**：harness（VGB 按策略条件成功率做 Metropolis 式回溯、用 base 剪枝的 A*、简单回溯、Branching）vs 同尺寸学生在其轨迹上蒸馏；扫描干净数据比例、迭代次数、轨迹数、来源分布；训练 CoT 长度 L 从 0 扫到 n_ops；LoRA rank；骨干尺寸。
4. **种子**：笔记未记录；**QED-Nano 只跑了一次**（作者承认）。
5. **预算**：理论上 harness 用至多 N² 次 oracle 调用与 O(N) 比特外部状态；Branching 教师用 85 次调用达到 43.6%，学生约 36%；**无算力对齐表**（笔记未记录）。
6. **统计**：QED-Nano 上 7 次调用以内的树形状，**增益置信区间都包含 0**（图 5b）；其余无 CI。
7. **接受**：不适用。
8. **主/副指标**：同尺寸学生 vs 教师的准确率差距。必报副指标：差距随学生尺寸变化（A* 上从 0.65 缩到 0.13，VGB 上最大学生超过教师）、简单回溯 harness 下同尺寸学生 ID 追平教师、模算术 n_ops=20 时 L=19/20 贪心解码追平 harness、LoRA rank 提高只 +2.2 点、换 4B 骨干超过教师。
9. **局限**（作者）：只用 SFT 蒸馏；理论是最坏情况下的表示下界；QED-Nano 只跑一次。笔记补充：可控实验模型极小（<12M 参数）；理论与实验都针对"多次调用 + 外部状态"的搜索型 harness，**没有覆盖 prompt 规则、观测格式化这类单次调用、局部的 harness 组件**。

---

# 第二部分：三段总结

## (a) 这些工作共同遵守的实验规范（我们要照着做的最低标准）

1. **held-out 测试集 + 方法锁定后只报一次**。AppWorld 的 Test-N/Test-C、Harness-Zero 的 100 题测试、CoTrace 的 OOD TB2.1/SWE-bench Lite 都遵循。
2. **部署条件下去掉训练期支架再评测**，已是常规而非贡献：Harness-Zero（去掉 h*、K、π_H）、PSP（val/test 都不带 σ）、PATS、SkillScaffold（skill-free 推理）、HAT（checkpoint × 4 部署 harness 全矩阵）、HiLL（"hinter is never used at evaluation"）、SAGE、LEAP、AHEAD。
3. **同时报"自带/进化 harness"与"放回固定/原始 harness"**（少数做到了）：HarnessAdapt-RL 的 2×2（Table 2/10）、CoTrace §4.3 外部 harness、Self-HPO 的 3×3、HAT 全矩阵、CHART 的 12 个 held-out harness、Multi-Harness RL 的训练外 weak-ReAct。
4. **每个机制都有消融**，且多数是对照表形式：HarnessRL（去 critic 64.5→59.5，再去记忆 58.1）、SkillScaffold（5 个消融）、Self-HPO（4 个）、CoHARL（5 个预算匹配消融）、HAD（4 个 + 教师查询翻倍）、COVE 路由消融、PATS（5 个）、HarnessAdapt-RL 三档 skill。
5. **候选接受必须"在当前冻结对象上实测"，不能靠假设**：HarnessRL 的 JIT critic、CoTrace 的 ratchet、Co-Harness 的 δ_in/δ_out、HarnessAdapt-RL 的两率规则、Self-HPO 的 v_k>v_best、Ecdysis 的严格大于、Yu 的 minibatch 提升。
6. **至少一条预算轴的记账**：rollout 数（HarnessAdapt-RL Table 13、WHALE）、GPU-h（CoTrace Table 5、PATS 180 GPU-h）、教师 token（Few Teacher Steps 的 C_i/C_tr）、教师查询次数（HAD 翻倍）、cluster-hours（HarnessRL）。
7. **关键对比做等预算控制**：WHALE（单组件基线预算 = 联合方法累计预算）、CoHARL（30 步预算匹配消融）、HarnessRL（同算力含冷启动）、HAD（教师查询翻倍）、Few Teacher Steps（两条成本轴）、UOPD（等干预率随机选轮）。
8. **主指标之外报机制性副指标**：泄漏（CoHARL 审计门、π-Distill 关键词检测、Harness-Zero 隐私扫描与视角 mask、CausalFlow 去 gold 消融）、行为恢复率（Harness-Zero Table 9）、组件采用率（Yu Table 2）、交互项（CoTrace / Self-HPO / CoHARL App. G）、TIMR（CoEvo-RSI）、行为频率（CHART PR%）、停滞恢复率（HAD）。
9. **解码与评测协议写清**：CoTrace 贪心、Ecdysis 温度 0、HarnessAdapt-RL 训练温度 1.0、Self-HPO avg@3、WHALE mean@8、HiLL Average@16、GEPA pass@1。
10. **多数提供代码**（Harness-Zero、WHALE、Self-HPO、CoEvo-RSI、SkillScaffold、PATS、HiLL、SAGE、GEPA、UOPD、OEC、Ecdysis、HarnessAdapt-RL、HarnessRL），环境版本锁定（AppWorld + Harbor）。

## (b) 它们普遍做得不好、我们可以做得更好的地方

1. **缺"放回原始 harness"的回测**。明确承认或缺失的：CoHARL（附录 E 原文承认未在共同 harness 下单独测策略增益，主表无"RL 策略 + 种子 SWE-mini"格）、CoEvo-RSI（未报进化后 checkpoint 在初始 harness 下的任务分）、WHALE（完全没有）、Yu et al.（训练与评测都在 h*）、Co-Harness（声称"Harness Debt"却没做去掉 harness 的评测）、Ecdysis（根本不训练）。**Self-HPO 是最有教育意义的反例**：3×3 里 H0P1 只有 +0.7，说明第一轮策略增益大多依附于当轮 harness。CoTrace 给出最锋利的负面证据（"Checkpoint-only gains largely disappear under a foreign runtime"，SFT 在 SWE-bench Lite 上 34.7% → 24.7%）。
2. **缺交互项**。只有 CoTrace（I=0，增益可加）、Self-HPO（+1.6）、CoHARL（描述性，TB-2 上甚至为 −4.5）报了交互项。其余全部只报联合分。
3. **单训练种子 / 无种子方差**。Yu（SFT-corr 种子数未说明）、HarnessAdapt-RL（1 次训练、3 次只是同一 checkpoint 评测，作者自认）、CoTrace（每链 1 次）、PSP（1 次）、Harness-Zero（单 seed 42）、HAD、LEAP、AHEAD、Scaf-GRPO、GEPA、Self-HPO、CoHARL、CoEvo-RSI、Ecdysis、COVE 全部是单次。做到 3 个训练种子的只有 HarnessRL、PATS、Multi-Harness RL、NICE、LESS、π-Distill。
4. **缺功效分析 / MDE**。只有 Multi-Harness RL 报 MDE80（500 题、k=8 时 0.88–1.14pp；k=4 时 1.19–1.42pp）与同配置重跑约 6% 题目结果不一致；CoTrace 报单次评测噪声 ±2/102；Yu 报 SEM。**没有一篇做事前的样本量计算**。
5. **接受/晋升规则不是显著性检验**。HarnessAdapt-RL 原文明说（"the acceptance rule does not test statistical significance"）；CoTrace 的 w>ℓ 在 ±2 噪声下很可能把 3 win / 1 loss 当成晋升；Ecdysis、Self-HPO、Co-Harness 都是严格大于；HarnessRL 的接受带是启发式、文中未证明带内指导的学习价值更高。做了多重比较校正的只有 Multi-Harness RL（99% Bonferroni CI）。
6. **预算口径单一或不对齐**。Yu（模仿组数据量未报告）、OEC（按样本条数而非教师 token）、UOPD（只有等干预率随机这一处严格对照）、Harness-Zero（无教师调用/token 对齐）、LEAP（完全没有教师预算口径）、WHALE（proposer 开销不入 rollout）、HarnessAdapt-RL（教师 token 未统计，rollout ≠ 计算量）、CoTrace（SFT 与 RL 算力未对齐）、HiLL/SAGE（只报耗时倍数，未跑等算力基线）、COVE（有 token 记账但无等预算臂）。
7. **在测试集上选 checkpoint / 选配置**。WHALE（Algorithm 1 第 17 行直接写 D_test）、HiLL、SAGE、OPSD、Scaf-GRPO、π-Distill（峰值滑动平均）、Yu（LoRA rank 取 best scores）。**PSP 是在 val 上选的正面例子**。
8. **"按当前学生自适应"没有与"数据更多样"分离**。PSP 冻结 64 条指令池 20.7 vs 在线 21.8；SAGE 在线比离线多提示只高 2.0（单模型单设置）；Self-HPO 固定搜索集只 −1.5。
9. **缺"已知有害数据"的负对照**。只有 Harness-Zero 的 oracle 答案审查（98.6% → 15%）与 Yu 的完整专家模仿（78.0 → 63.1，7 任务全降）；PATS 的静态技能库热启动（即时 SR 更高、最终无支持 SR 低 10.47 点）是另一个好范例。
10. **泄漏很少被量化**。Harness-Zero 有隐私扫描与视角 mask 但笔记未记比例；π-Distill 报评测期泄露 <3%；CoHARL 有审计门；CausalFlow 用"去 gold"消融量化依赖。LEAP（只靠 prompt）、PSP（σ 含具体 API 名与参数形状、无后过滤）、Self-HPO（提议器能读参考修复）、Yu（专家能读失败 checkpoint）都没有过滤或报告。
11. **效用分数从不做"分数 vs 真实增益"的样本级验证**。NICE、LESS、GradAlign、CROPI、DITS、Montessori 都没有；只有 SkillScaffold 做了效用分档 vs 实测增益（单调上升）和 GradAlign 报分数可重复性（k=32/128/512 时 Pearson 0.30/0.49/0.79）。
12. **测试集偏小**。AppWorld Test-N 只有 56 个场景（1 场景 ≈ 1.79pp）、Co-Harness 每集 30 题、AIME 30 题、CoTrace 的 102 题 promotion split 还被两类晋升反复使用（选择偏差）。
13. **跨模型 / 跨 harness 泛化少**。Ecdysis 是例外（Qwen3-8B 上进化、另 4 个模型上测）；CHART 测 12 个 held-out harness；Multi-Harness RL 测一个训练外 harness。

## (c) 对 MSH 协议设计的具体建议（每条注明来源）

**臂（arms）**

1. **P2 最小可行臂集 ≈ 15 个**：L0–L4 固定档（5）+ random-level + MSH + 外部方法 5 个（PSP-SFT、Harness-Zero、CausalFlow-L4、AHEAD-hint≈固定 L1、OP-SHORT）+ 选档信号消融 2 个（仅依赖度 / 仅稀有度）+ 完整专家模仿负对照。来源：proposal §7.3 已列四类；HarnessAdapt-RL 的三档 skill（32.7 / 38.3 / 34.1）与 Scaf-GRPO 的最小充分粒度说明"固定档"是必须有的对照；Yu 的模仿退化与 Harness-Zero 的 oracle 审查说明负对照必须有。
2. **必须加"冻结干预池（多样性匹配）"臂**，用来把"按当前学生自适应"与"干预更多样"分开。来源：PSP Table 8（64 条冻结池 20.7 vs 在线 21.8）。这是 MSH 自适应卖点的唯一直接检验。
3. **必须加"等干预率随机选状态"臂**，把"在哪干预"与"干预多少"分开。来源：UOPD（unseen 88.8 vs 随机 83.8）。
4. **F2S/拼接必须做三臂且监督 token 对齐**：带反馈直接训练 / HAT 式 cue dropout（删提示保留标签）/ MSH 拼接（含合法性过滤）。来源：HAT Table 4（Direct 在 H1 下 16.51–32.45 vs Base 59.93）与 PSP D.4（跨视角崩溃）、Scaf-GRPO F.5（47.3 vs 50.9）、SAGE off-policy（56.5 vs 59.2）三处独立证据都说明"保留提示训练"可能是更强的对照，不能当稻草人。
5. **必须加 GEPA-on-H_serve（不训练）与 GEPA+MSH 叠加两臂**。来源：GEPA 表 1（Qwen3 8B 上 +9.62 vs 24k rollouts 的 GRPO +3.68）。审稿人必问"为什么不直接优化部署 prompt"。
6. **加 harness-matched SFT 与 mixed-pool SFT**，排除"MSH 的收益只是数据格式与 H_serve 一致"。来源：CoTrace。
7. **预注册一个主对比**（MSH vs 最优固定档），其余臂作为次要对比并做多重比较校正。来源：Multi-Harness RL 是唯一做 Bonferroni 的（99% CI），而它的结论恰恰是"所有 RL 臂增益都低于检测阈值"。

**任务量**

8. **P1 描述统计用 20–30 个失败状态；P2 正式比较至少覆盖 dev_val 全部 27 题失败集**，并在预算允许时扩到 train 的 90 题。来源：Few Teacher Steps 在 HotpotQA 上各配方差距仅 1–2 点、dev 95% CI 宽约 ±1.8 且重叠；CoTrace ±2/102；Yu +1.7 vs SEM 0.67–0.97；GEPA 的 GRPO 24k rollouts 只有 +3.68。**结论：预期效应量就是几个点，靠加臂不如靠加种子。**
9. **bootstrap 单位必须是场景（scenario），不是任务**。来源：AppWorld 每场景 3 个任务、同场景构成对比集（g2）；Harness-Zero 只报 SGC（56 场景，1 场景 ≈ 1.79pp）；proposal §7.5 已写"按场景做配对 bootstrap"。
10. **P1 的第一道 Go/No-Go 用"单步可修复率 ≥ 30%"**（proposal 已有），并预先设计迭代修复。来源：AHEAD Table 2（限制每条轨迹只标一个错误步最多掉 25.7 点）与 CausalFlow 附录 D.1（多数被修复轨迹只有 1–3 步 CRS=1）——两者并存说明"单步替换能翻转结果"≠"轨迹只有一处错误"。

**种子**

11. **每个臂 ≥3 个训练种子，且与评测重复严格区分**。来源：HarnessAdapt-RL 作者自认"3 次重复只是对同一 checkpoint 评测，CI 不反映训练种子方差"；做到 3 个训练种子的有 HarnessRL（种子标准差均 <1）、PATS（80.71±1.54）、Multi-Harness RL、NICE/LESS、π-Distill。
12. **评测侧固定解码**（AppWorld 起始状态可重置 + 确定性 verifier → greedy pass@1 即可），若用采样则写明 avg@k。来源：CoTrace 贪心、Ecdysis 温度 0、Self-HPO avg@3、WHALE mean@8、HiLL Average@16。

**统计口径**

13. **每个对比都报配对 bootstrap 95% CI**，二值逐任务结果用 McNemar。来源：HarnessAdapt-RL 的配对 bootstrap（+0.7 [−0.9, +2.3] 这种"不显著"的结论正是靠它才说得出口）；CoTrace 的 McNemar p=0.52。
14. **P1 先测噪声再定样本量，并报 MDE80**。来源：Multi-Harness RL（MDE80 0.88–1.14pp @ k=8/500 题；同配置重跑约 6% 题目翻转）；CoTrace ±2/102。proposal §7.5 已写"P1 先估噪声，再按 80% 功效算 MDE"。
15. **报 SEM 但不把它当显著性**。来源：Yu 报 SEM ±0.67–0.97，而 +1.7 的增益与 SEM 同量级。
16. **必须做 κ̂ / ΔU 的可靠性预实验**：两次独立估计的符号一致率与 Pearson。来源：GradAlign App. E（k=32 时 Pearson 仅 0.30，k=512 才 0.79）；SkillScaffold 图 2（rollout 估计符号不一致率 K=1 时 23%、K=8 时 16%）；HarnessBandit 的跨 harness 余弦只在 ±0.03 内波动。**这决定 m、n 与 rollout 预算，不能事后补。**
17. **报告 β 的敏感性**。来源：g9 笔记指出 β 取得很低时 MSH 的定位器与 CausalFlow 的 CRS（K 个提议里成功 1 个即算）几乎相同，审稿人会把 MSH 看成"CausalFlow 取 K=m"。proposal §7.4 已列 β ∈ {0.25, 0.5, 0.75}。

**接受/晋升规则**

18. **不要用"严格大于"式规则**（Self-HPO、Ecdysis、Co-Harness、CoTrace 的 w>ℓ 都是）。改用**噪声带 + 配对 CI**：候选与在任者配对 bootstrap，CI 不含 0 **且** Δ 超过 P1 估出的噪声底（CoTrace 的 ±2/102 类比）才接受；平局只在运行无基础设施异常时接受（CoTrace 的做法）。
19. **教学 harness 的档位选择用标定带**，下界 = 同任务独立组之间空变异的 95 分位、上界 = 组内奖励极差中位数。来源：HarnessRL §3（其上界正是用来拒绝"帮得太多"的指导，Fig.2 中 Δg=+31.7 > 28.0 被拒）；CoTrace 另有"17 个在 evolve 集上赢的候选只有 9 个在 promotion split 上变好"的直接教训。

**预算对齐**

20. **四轴记账**（proposal §7.5 已有 C_env / C_teacher / C_score / C_train），具体借法：教师侧分"生成的全部 token（含被验证拒绝、被合法性过滤、被淘汰的）"与"实际进入训练的 token"两轴（Few Teacher Steps 的 C_i / C_tr）；**必须单列学生重试、环境步数与 scorer 前向**（g5 笔记明确：提示级干预几乎不花教师 token，只按教师 token 对照会占便宜）；单组件基线预算 = 联合方法累计预算（WHALE）；含冷启动的同算力对照（HarnessRL）；教师查询翻倍对照（HAD）。
21. **报 GPU-h/已安装任务或 /每轮**，因为评测/搜索成本可能远大于训练。来源：CoTrace Table 5（评测 37–57%、harness 搜索 14–57%、SFT 梯度步只占 4%）。MSH 的对应项是每状态 5×m×n 次续写的阶梯搜索成本（proposal §7.5 已估 m=n=4 时约 80 次 + 定位 K×n 次）。
22. **教师/环境侧"失败尝试"也要入账**：被丢弃的学生 rollout（OEC 切换前就结束的）、被拒的 harness 提案（HarnessAdapt-RL 的 9 提 6 收）、被审查拒绝的回复（Harness-Zero）。

**必报副指标（proposal §7.5 已有，补上出处）**

23. **每轮必报 J(θ, H₀)**。来源：CoHARL、CoEvo-RSI 都没做；Self-HPO 的 H0P1=+0.7 提示**前几轮这一项可能接近 0，Go/No-Go 不宜设在第 1 轮**。
24. **交互项 I_t 至少做到 Self-HPO 的 3×3 粒度**（每轮 H_i × θ_j）。来源：Self-HPO 表 3、CoTrace 表 3、CoHARL 附录 G（同一交互项定义，可作先例）。
25. **剪枝验证用"按组件类别隐藏 / 改为硬屏蔽"的评测协议**。来源：HAD 表 4（隐藏行为监测 63.43→55.97；隐藏状态跟踪 →37.31；硬屏蔽 →55.22）。**并且注意 HAD 的教训：硬屏蔽比信息提示差 8.2 点，MSH 的检查类 hook 应默认做成提示而非拦截**（experiment_protocol.md §6 已记录本地负结果：全局文本规则与动态 note 都低于 H0，与此一致）。
26. **泄漏率必须量化**：隐私字符串扫描 + 审查者视角 loss mask（Harness-Zero）、关键词检测与**评测期泄露率**（π-Distill）、"去参考解"消融（CausalFlow 表 11）、隐藏测试访问审计门（CoHARL）。
27. **报 harness 组件采用率**（Yu Table 2：模仿后"领域计算配方"组件使用率 30.8% → 76.1%），用来区分"学到了能力"与"更依赖支架"。
28. **报"干预身份泄漏"诊断**：同一失败状态的多种干预重放若进同一比较组或一起训练，优势/标签会编码"用了哪种干预"。来源：Multi-Harness RL（Cross 归一化下优势预测 harness 身份超额 +4.48pp）。
29. **报"已会做的题是否变差"**：Self-HPO 的 Resolved 组 pass@1 −2.2，剪枝前后应做同款分组报告。
30. **报廉价副作用监控指标**：TIMR（CoEvo-RSI）可作为每次部署 harness 改动的副作用监控。

**必须避免照搬的做法**

31. 不要在测试集上选 checkpoint / 选 LoRA rank（WHALE、HiLL、SAGE、OPSD、Scaf-GRPO、π-Distill、Yu）；照 PSP 在 dev 上选。
32. 不要只报 (θ_k, h_k) 配对（WHALE、Yu、Co-Harness、CoHARL）。
33. 不要每题只跑 1 条 rollout 做候选选择（WHALE 1/256、Self-HPO 每题 1 次）——WHALE 自己的 "noisy extreme" 就是代价。
34. 不要把基线数字直接抄自他人论文（HiLL 抄 SAGE、AHEAD 抄 Lu et al. 2026b）。
35. 不要把 AppWorld 的 train+dev 口径混用：147（Harness-Zero）/ 165（论文 v1）/ 90+57（PSP 与 proposal P0 核对一致），必须在 manifest 里锁版本与 SHA。

**功效预期（写在协议里）**

36. 预期 Δ 只有 1–3 点，因此 P1 必须先产出三样东西再定 P2 规模：(i) 逐任务重跑翻转率（Multi-Harness RL 约 6%；CoTrace ±2/102）；(ii) κ̂ 的种子间一致性（GradAlign k=32 时 Pearson 0.30）；(iii) 单步可修复率（≥30% 的 Go/No-Go）。来源：Few Teacher Steps（1–2 点、CI 重叠）、Yu（+1.7 vs SEM 0.67–0.97）、GEPA（GRPO 24k rollouts 仅 +3.68）、Multi-Harness RL（所有 RL 臂增益都低于检测阈值）。

---

# 补充：材料里确实缺失、建议另行核实的字段

以下字段笔记明确写"未在文中找到"或笔记未记录，若协议要用到，需回原文或联网核实（我未做联网）：

- **GEPA**：reflection LM 用的是哪个模型；多 seed/CI（论文只有单次结果）。
- **CausalFlow**：各 benchmark 题数；种子；修复后"让学生无帮助续写"的描述（笔记明确"未在文中找到"）；验证时后继步是 agent 重新生成还是按依赖重算。
- **AHEAD**：各环境任务数；种子；教师 token 记账。
- **HAD**：WebShop / ScienceWorld 任务数；种子。
- **COVE**：各任务集规模；w、ε、N、k、τ_c 与释放阈值的取值；种子；训练 token 的绝对口径。
- **Ecdysis / CoEvo-RSI / Self-HPO / Model or Harness?**：任务数与种子均未记录；CoEvo-RSI 的 δ_prom 取值未找到；Self-HPO 的预算记账表未记录。
- **HiLL**：泄露提示的具体判定方法未找到；种子未报告。
- **LEAP**：教师 token 数、纠正样本数、带特权教师自身成功率均未找到；验证集规模未说明。
- **Yu et al.**：SFT-corr 的训练种子数；模仿组数据量；每任务题数。
- **Before They Can Solve**：无 CI（作者承认）；SFT 只有 3 个点。
- **Scaffold Separations**：各合成任务规模；算力对齐表；除 QED-Nano 外的 CI。
- **AppWorld 口径**：train+dev 到底是 147 / 165 / 90+57，需锁版本（proposal §7.2 的 P0 核对给出 90/57，与 PSP 一致）；中途 `save_state/load_state` 是否覆盖 DB + IPython 变量 + 消息历史，需到官方仓库核实（g2 建议最稳方案是"重置后重放已记录的前缀代码"）。

关键文件路径（绝对）：
- `/home/work/cjy/MSH-github/document/reading_notes/g1_core_coevolution.md` … `g9_repair_and_distillation.md`
- `/home/work/cjy/MSH-github/document/reference_paper.md`（§5"评测与统计协议借鉴"是最集中的统计/预算条款）
- `/home/work/cjy/MSH-github/document/MSH_CoEvolution_Research_Proposal.md`（§3 三张表在 120–192 行，§7 实验设计在 595–668 行）
- `/home/work/cjy/MSH-github/document/experiment_protocol.md`、`/home/work/cjy/MSH-github/document/full_experiment_plan.md`（现有 P2/P3 协议，含已验证负结果）
- `/home/work/cjy/MSH-github/paper/README.md`（46 篇分类索引）