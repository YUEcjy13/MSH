# 集群侧状态同步与完整实验协议请求（2026-12-18）

用户明确要求：**停止逐步试错，不再做一轮看一轮的 smoke；先把实验设计、整体链路、数据/统计协议一次定完整，再开启全量实验。**

## 1. 已完成且可复用的修复

- **P0-A**：`DATA_ROOT` 跟随 `APPWORLD_ROOT`；自定义任务 `compiled_solution.py` 只有 canary 时回退 `solution.py`。已实测扩展任务 `9a1c4e2_1` 返回 1750 字符参考解。
- **P0-B**：`Repairer` 现在对 repaired 轨迹做 `verify_spliced`；`build_round_data` 只接受 replay-clean、train split 的修复，并记录 `clean_filter`。
- **P0-D**：`students.py` 在 API 后端收到 vLLM alias 时直接报错。
- **P0-E 部分**：rollout worker 每任务重启；失败面板按 task_id 排序后截断；记录 `n_failures_total`。
- B2 全量轮已能在 L20 上直连教师 API 跑通。

## 2. 最近一次有效但被暂停的运行（不是结论）

作业 `1981152`，run `b2_full_20261218_115008`：

- train rollout：174 条，总失败 **136**；
- 修复面板：固定 24 个失败状态；
- 结果：**12 repaired**（全部 replay_success=True）、10 multi_step、2 no_candidates；
- 路由：3 个 internalize 簇（`missing_search_query`、`unauthorized_no_access_token`、`wrong_file_categorization`），其余 defer/unlocated；
- Stage B：38 条 warm-start + **3 条** internalize 修复 = 41 条，1 epoch，loss 0.126，θ1 adapter 已生成；
- Stage C（dev_val + 84 dev_sel 2×2）启动后按用户要求取消，**没有有效 θ 对比结果**。

这个结果说明一个关键问题：**24 个失败状态 × m=n=2 × n_min=3，只产生 3 条可训练修复**，不足以支撑“MSH 内化有效”的结论。继续按当前面板加轮次，只会重复低信息量实验。

## 3. 尚未接上的完整链路

当前 B2 只有：
`rollout → repair → internalize SFT → dev_val → θ0/θ1 H0 评测`。

还缺：
1. `round_harness_probe` 生成外化候选；
2. `component_accept` 在 dev_sel 上做 H0 vs H0+candidate 配对接受；
3. 真正的 `H1`、四格 `θ0/θ1 × H0/H1` 和交互项 `I_t`；
4. `round_teach` 在 dev_val 失败集上进化 G；
5. 多轮之间的 retention/replay buffer，而不是每轮固定 38 条 warm-start + 本轮修复；
6. warm-only 对照、κ 加权/shuffled 对照；
7. B 线结构性多样性修复与独立 final。

## 4. 请你们给出“一次到位”的完整协议

不要只给原则，请给可直接执行的表格/清单，明确到可以写进 slurm：

1. **数据定位**：B2 30 族是训练/诊断池还是仍要修成 benchmark？正式泛化只报官方 test 吗？final 是否必须池外新建、多少族/条？
2. **主实验臂**：至少哪些 arm？我理解必须包含 warm-only、repair-unweighted、repair-κ-weighted、完整 MSH（含 H/G），是否还要固定 L0–L4、random、κ-shuffled？
3. **每轮面板**：24/30/更多？分层规则（应用×难度×能力）？是否允许同一状态跨轮重复？每轮是否重新采样？
4. **训练数据组成**：warm-start、本轮修复、历史修复、当前成功轨迹各占多少？是否做 replay buffer？每轮训练 token/步数预算如何对齐？
5. **H/G 阶段顺序**：先 H 后 G 还是并行？H 候选从哪些簇生成？接受门用什么统计（场景聚类 bootstrap、最小样本数）？G 的 proposal 在多少 dev_val 失败上评估？
6. **统计协议**：primary metric、场景/族级聚类、seed 数（训练 seed 与 rollout seed 分开）、MDE、多重比较、停止规则；B2 84 dev_sel 是否足够，还是必须扩到多少？
7. **失败/回滚规则**：SFT 无提升、repair 太少、H 无候选、G 全拒时，是继续下一轮、回滚还是停止？预注册的接受/拒绝条件是什么？
8. **全量预算与时间表**：一次正式运行需要多少 GPU 小时、教师 token、磁盘；L20/A6000/gpuB 如何分工；预计几轮、每轮多久。
9. **验收产物**：每轮必须落盘哪些文件、哪些哈希、哪些日志；什么条件下才允许称“MSH 有效”。

## 5. 我的初步建议（供你们反驳）

- 先补 **warm-only 对照**，否则无法归因；
- 面板从“前 24 个失败”改为“按应用×难度分层 30 个”，并记录总失败数；
- B2 先修结构性多样性/边界 decoy，再谈 final；30 族目前不能当 benchmark；
- H 侧如果接受门仍数学上必然拒绝，就把贡献 3 收缩为内化+教学两方，诚实报告 H negative；
- 正式统计以场景/族级聚类 bootstrap 为准，A 线只作 pilot。

请直接给出一份**可以照着执行的正式实验协议**，包括 arm 表、数据表、轮次表、统计表和预算表。我们不再按当前方式一轮一轮试。
