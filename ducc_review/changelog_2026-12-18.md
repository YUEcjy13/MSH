# 代码改动记录（2026-12-18，外置大脑实现）

> 基线 `c09fbcc`。全部改动已本地跑过测试：新增 `tests/test_protocol_20261218.py` 25 项全通过；
> 全量套件 `88 passed / 13 skipped`，剩余 3 个 error 与 1 个 failure 都是本机缺 `torch` 导致的既有问题（`test_bugfixes_20261217.py::test_sft_labels_include_im_end_and_skip_fewshot_match`、`test_students_stop.py`、`test_train_sft_truncate.py`、`test_weighted_sft.py`），与本次改动无关。
> 协议见 `protocol_2026-12-18.md`；本文件只讲"改了什么、为什么、你们要注意什么"。

---

## 0. 改动总览

| 文件 | 类型 | 一句话 |
|---|---|---|
| `msh/search.py` | 改 | 配对 bootstrap 支持按场景/族聚类重采样；新增 `bootstrap_report` |
| `msh/power.py` | 新 | 噪声分解、MDE、所需题数/重复次数、设计表 |
| `msh/evaluation.py` | 改 | 逐任务成功率、基础设施错误分离、**完整 2×2 + $I_t$ 的聚类 CI** |
| `msh/repair.py` | 改 | 全阶梯模式、**逐档导出拼接轨迹**、κ 与选择键分离、续写预算可配 |
| `msh/splice.py` | 改 | `verify_spliced` 接收 harness_suffix/obs_hook |
| `msh/arms.py` | 新 | **从同一次修复运行切出所有对照臂** + 等监督预算 + keep_help |
| `msh/sft_data.py` | 改 | 不再硬编码 `split="train"`；干净修复为 0 时硬失败 |
| `msh/backends.py` | 改 | rollout 结果排序、`rollout_repeats`、修复后端透传新参数、数据构建失败不静默 |
| `msh/profile.py` | 改 | D1 比例版、路由不再"未测就外化"、**逐状态内化路由** |
| `msh/round.py` | 改 | **真正的回滚**（theta/harness/teaching 只在 accepted 时推进） |
| `msh/pipeline.py` | 改 | harness 更新的 accepted 不再硬编码 True |
| `msh/panel.py` + `scripts/select_panel.py` | 新 | 确定性分层失败面板 |
| `scripts/preflight.py` | 新 | 提交前 fail-fast 自检 |
| `scripts/eval_matrix.py` | 重写 | k 次重复、聚类 CI、2×2 与 $I_t$、基础设施错误即失败 |
| `tests/test_protocol_20261218.py` | 新 | 25 项单测 |

---

## 1. 统计基础

### `msh/search.py`
- `paired_bootstrap_ci(a, b, n_boot, seed, groups=None)`：`groups` 给出与分数等长的簇标签，**按簇整体重采样**。
  原来按 index 重采样，而 AppWorld 同场景的 3 个任务高度相关，会低估 CI 宽度 → 接受门偏松。
  不传 `groups` 时行为与原来完全一致（向后兼容）。
- 新增 `bootstrap_report(a, b, groups, n_boot, seed)` → `{delta, ci95, se, p_one_sided, n, n_clusters, resample_unit}`。

### `msh/power.py`（新）
- `paired_se_binary(discordance, n_tasks, repeats, design_effect)`、`mde_from_se`、`required_tasks`、`required_repeats`
- `decompose_variance(repeat_scores_a, repeat_scores_b)`：把配对方差拆成**采样分量**与**任务分量**，
  用来判断"加 k"还是"加题"更划算（A 线数据表明采样分量占绝大多数）。
- `design_table(...)`：协议 §7.1 那张表的生成器。
- `noise_report(per_task_rates, groups, reference_rates)`：从已完成的评测反推 SE/MDE/设计效应。

### `msh/evaluation.py`
- `per_task_success(trajs_by_task)`：k 次 rollout 的逐任务成功率，**剔除 `stop_reason=="error"`**（崩溃不等于模型失败）。
- `infra_error_count(...)`、`task_groups(ids, groups)`（默认按场景前缀聚类）。
- **`two_by_two_report(cells, groups, n_boot, seed)`**：输入 `(theta, harness) → {task_id: score}` 的四格，
  逐任务计算 $I_i=(y_{11}-y_{10})-(y_{01}-y_{00})$，给出 $I_t$ 及其**聚类 bootstrap CI**，外加 model_gain / harness_gain 的 CI。
  只用四格都有分数的任务，并报 `n_tasks`/`n_clusters`——**部分完成的运行不会被误当成完整 2×2**。
  这补上了此前 `interaction_term` 只有测试在用、没有任何生产调用点的缺口。

---

## 2. 修复与拼接（让所有臂共享一次运行）

### `msh/repair.py`
- `Repairer(..., full_ladder=False, export_all_levels=False, verify_all_levels=False, continuation_extra=15, verify_harness_suffix=None)`
  - `full_ladder=True`：关闭两个早停（`first_ok==0 就 break`、`level > first_ok+extra_levels 就 break`），5 档全跑。
    **这同时让式 (1b) 变成可检验的，而不是被写死成前提。**
  - `export_all_levels=True`：每个有接受动作的档位各自导出拼接轨迹（`LevelResult.spliced`）。
    续写在估 Q 时已经产生，所以**导出不额外花 rollout**；只有 `verify_all_levels=True` 才每档加一次 replay。
  - `continuation_extra`：`0` 表示续写预算与部署预算一致。**协议规定正式口径用 0**（原来的 15 会让"只因步数更多才成功"的续写被算成修复，系统性抬高 Cov/Q̂）。
- `LevelResult` 新增：`n_sampled_raw`（尝试次数）、`kappa_per_token`（**始终是式 (1) 的 κ**）、`selection_key`（该臂实际最小化的量）、`spliced`、`verify`。
- 修掉三处会污染结论的细节：
  1. `n_sampled` 现在是**真正产出代码的采样动作数**（原来把没产出 code block 的采样也计入 m，稀有度被高估）。
  2. `spliced.meta["msh_kappa_per_token"]` 现在**永远写 κ**，`msh_selection_key` 单独存。
     原来在 `selection="dependence"/"rarity"/"level"` 时把选择键写进了 κ 字段，导致这些基线的 SFT 权重变成 `exp(-dependence/Tw)`，与论文式 (3) 不一致。
  3. `res.status` 的死分支（`"repaired" if spliced.success else ("partial" if force else "repaired")`）改成显式三分支。
- `_export_level()`：把某档的拼接轨迹按与主路径一致的方式标注 meta 并落盘。

### `msh/splice.py`
- `verify_spliced(traj, harness_suffix="", obs_hook=None, max_steps=None)`。
  原来用裸 `ReactCodeAgent()`，在 H≠H0 时会把任何在 $H_t$ 下产生的轨迹判成 replay mismatch。
  默认参数保持原行为，向后兼容。

### `msh/arms.py`（新，协议 §5.1 的实现）
- `ARMS = warm_only, msh, L0..L4, random, dependence, rarity, level, kappa_shuffled, unweighted, keep_help`
- `clean_levels(repair)`：只保留 replay 干净（`replay_success` 且无 mismatch、无 `help_in_history`）的档。
- `select_arm_states(repairs, arm, seed, kappa_max)`：纯函数、确定性；`warm_only` 返回空；`L*` 只取该档存在的状态；`random`/`kappa_shuffled` 用固定 seed。
- `pad_to_budget(base, extra, target)`：轮转重复 warm-start 记录直到监督预算（字符代理）对齐，
  **避免"修复数据多的臂"同时获得更多梯度步**。
- `build_arm_dataset(...)`：落盘 JSONL + summary（状态数、档位直方图、κ 均值、预算、`digest`）。
- `inject_help(record, help_text, k_star)`：`keep_help` 臂——把帮助消息作为 user turn 插回 $a^\star$ 之前并平移后续 segment 索引。
  PSP D.4 / HAT Table 4 / Scaf-GRPO 都显示"训练时保留提示"是强基线，MSH 的拼接构造必须跟它比，而不是跟稻草人比。

---

## 3. 数据与训练

### `msh/sft_data.py`
- `export_repair_records(..., split_map=None)`：`rec["split"]` 改为**查 split map**（缺失记 `unknown`），不再硬编码 `"train"`。
- `build_round_data(..., allow_empty=False)`：过滤后干净修复为 0 时**抛 RuntimeError**，
  避免"这一轮其实只训了 warm-start"却被当作 MSH 轮次报告。`SubprocessTrainingBackend` 已接住这个异常并返回 `accepted=False`。

### `msh/backends.py`
- `RolloutBackend.rollout(..., seed=None)` 返回值按 `task_id` 排序；新增 `rollout_repeats(tasks, harness, repeats)`（`seed + r*1000`）。
- 崩溃兜底轨迹的 `harness_id` 改为取 payload（原来硬编码 `"H0"`，arm 标签是错的）。
- `RepairBackend` 透传 `kappa_max / selection / full_ladder / export_all_levels / verify_all_levels / continuation_extra / harness_suffix`。

---

## 4. 路由与回滚

### `msh/profile.py`
- 新增 `deployable_d1_ratio(levels, min_share=0.5, forbidden=(1,3,4))`：
  严格版 `deployable_d1`（要求簇内**全部**是 L2）会让外化恒为 0；比例版要求 L2 占比 ≥0.5 且无 L1/L3/L4。
  **原函数保留不动**（你们的 `test_d1_deployability` 仍然通过）。
- `route(..., allow_unmeasured_externalize=False, keep_deployable=False)`：
  - 默认**不再**"增益未知就外化"（proposal §5.2 要求 Ĝ^ext 的 CI 下界 > 0）；
  - `keep_deployable=True` 时不覆盖 D2–D4 审计写进 `deployable` 的值。
  - `msh/round.py` 通过 `RoundConfig.allow_unmeasured_externalize=True` 显式打开候选生成，
    **候选 ≠ 接受**：组件仍必须过 `component_accept` 才能进 H。
- 新增 `state_routes(repairs, kappa_max)`：**逐状态**内化判定（状态自身最小 κ ≤ κ_max）。
  簇级路由需要 n_min 且对 κ 取平均，在 24 状态面板上会只剩 3 条可用修复——这正是上一轮 B2 的瓶颈。

### `msh/round.py`
- **真正的回滚**：此前 `state.theta_path / state.harness / state.teaching` 在判断 accepted 之前就被覆盖，
  manifest 里的 `"rolled_back"` 只是一个标签。现在只在对应 update 被接受时推进。
- `RoundConfig.allow_unmeasured_externalize`（默认 True，含义是"允许生成候选"）。

### `msh/pipeline.py`
- `update_harness` 的 `accepted` 不再硬编码 `True`：只要有候选因为 `no_eval_backend` 没被实际评测，就返回 `accepted=False` 并写明原因。

---

## 5. 面板、preflight、评测脚本

### `msh/panel.py` + `scripts/select_panel.py`（新）
- `stratified_panel(failures, families, max_n, per_stratum, seed, apps, exclude)`：
  按 `app × difficulty × capability` 分层、轮转抽取，**纯函数、同输入同输出**；支持 `--exclude`（跨轮不重复）。
- 面板 json 记录选中 id、各层计数、总失败数、seed、每题元数据。

### `scripts/preflight.py`（新）
逐项 fail-fast：`APPWORLD_ROOT`、split 互斥与 test 冻结、`MSH_STUDENT=vllm`、warm-start 文件、θ0 adapter、
面板是否为 train 子集且由 `select_panel` 产生、`--check-reference`（逐个读 train/dev_val 参考解）、
`--check-teacher`（一次极小教师调用）。任何一项不过就 `exit 1`。

### `scripts/eval_matrix.py`（重写）
- 新增 `--repeats`（k 次重复）、`--group-by scenario|task`、`--n-boot`、`--allow-infra-errors`。
- 每个 cell 落 `per_task_success` / `n_infra_errors` / `tgc`；两两比较用**聚类** bootstrap 并附 `noise_report`；
  两个 alias × 两个 harness 时自动输出 `two_by_two`（含 $I_t$ 与 CI）。
- 有基础设施错误时默认 `exit 2`（除非 `--allow-infra-errors`），**不允许把崩溃静默计成失败**。
- ⚠️ `matrix.json` 的结构变了（`cells` / `comparisons` / `two_by_two`）。仓库里没有其他消费者（已 grep），
  但如果你们的 slurm 或临时脚本解析过旧结构，需要同步。

---

## 6. 你们需要注意的行为变化（可能影响已有数字）

1. **`n_sampled` 语义变了** → 稀有度项 $\log(m/|\mathcal A_\ell|)$ 的 $m$ 变小，**κ 的数值会与之前略有不同**。历史结果不要与新结果混表比较。
2. **`msh_kappa_per_token` 现在永远是 κ** → `dependence`/`rarity`/`level` 基线的 SFT 权重会变（这正是要修的不公平之处）。
3. **`route()` 默认不再"未测就外化"** → 直接调 `profile.route(kappa_max)` 的脚本（`scripts/round_diagnose.py:74`）行为会变；
   需要候选时请显式传 `allow_unmeasured_externalize=True`（`round.py` 已经传了）。
4. **`build_round_data` 在干净修复为 0 时抛异常** → 之前会静默只训 warm-start。
5. **`rollout()` 返回按 `task_id` 排序** → 依赖完成顺序的代码要复查（应该没有）。
6. **`eval_matrix` 退出码与输出结构变化**（见上）。

## 7. 我没有实现、但协议里要求你们补的

- `probe_repair_nll.py`：硬编码 `rows[221:]` 切片、且只测训练集状态 → 改为按 `meta.repair_only` 过滤，并支持 held-out（协议 §5.4）。
- `compare_repairs.py`：加 `--require-same-panel`（各臂 task_id 集合必须一致）、配对 bootstrap 与 CI。
- `teaching_evolution` 的 `min_states` 已在代码里支持，但 `scripts/round_teach.py` 还没传 20。
- `collect_psp.py` / `collect_hz.py`：加 `--task-ids`，与 MSH 用同一失败面板。
- `audit_custom_generators.py`：读 `specs.json` 的运行时题面（现在只比 docstring vs YAML，恒通过）。
- 成本四轴里的**学生生成 token**与**scorer 前向次数**仍未记录（`VLLMScorer` 无计数器）。
- `cluster.to_profile` 跨轮合并：**已在 `round.py` 层补上**（`_carry_profile` 把上一轮的 `history / ext_gain / ext_gain_ci / components / retention` 带进新画像，并在路由后调用 `profile.end_round()`）。**簇 id 跨轮对齐仍未做**——`build_catalog` 每轮从零贪心分组，簇名可能漂移，导致 `comp.cluster` 在下一轮查不到（剪枝与"重试被拒组件"会静默失效）。

---

## 8. 第二轮补齐（基于 `raw_pipeline_gaps.md` 的缺口清单）

| 文件 | 改动 | 为什么 |
|---|---|---|
| `msh/component_eval.py` | `compare_outcomes(base, cand, groups=None)` 改为**配对均值差 + 聚类 bootstrap**，notes 里带 `regression_rate / n_clusters / p_one_sided`；`ComponentEvaluator(groups=...)` | 原来 gain 是边际差、CI 是配对 bootstrap，两者中心不一致；且按 task 重采样偏松 |
| `msh/teaching_evolution.py` | `TeachingEval` 增加 `state_ids` / `per_state_kappa`；`TeachingEvolution(min_states=0, groups=None)`；`accept` 增加 `state_id_mismatch` 与 `insufficient_states`；新增 `kappa_on_common()` | 5 个状态上做 bootstrap 必然全拒，会把"样本不足"误报成"方法无效"；κ̄ 必须只在两版本都覆盖的状态上比 |
| `msh/teaching_eval.py` | `evaluate_repairs` 填充 `state_ids` / `per_state_kappa` | 让上面的配对检查真的生效 |
| `msh/pipeline.py` | `diagnose` 逐失败 `try/except`（记 `status="error"` 并继续）、`MSH_REPAIRS_PARTIAL` 增量落盘、`cost["n_repair_errors"]` | 一个状态崩掉就丢掉几小时已完成的工作 |
| `msh/repair.py` | κ 打分与 logprob 排序包 `try/except`，失败时退化为 `kv=float(level)` | scorer 超长/5xx 会直接崩掉整轮 |
| `msh/backends.py` | `student()` 移到 `try` 之外（配置错误直接抛出，不再变成"模型失败"）；`_rollout_one` 用 `harness_resolver` | `MSH_STUDENT` 配错时评测会静默变成全 0 |
| `msh/agent.py` | `ReactCodeAgent(harness_resolver=...)`：在 world 建好后按**真实 instruction** 解析 `(prompt_suffix, obs_hook)` | `task_features` 触发器此前永远不命中，`Scope`/状态局部是死代码 |
| `msh/harness.py` | `hook_spec(task_id, instruction)`：按 task_features 过滤，并输出 `max_fires` | 之前 `max_fires` 被静默丢弃，组件可以在一条轨迹里无限刷屏 |
| `msh/externalize.py` | `_component_id(cluster, kind, round_index)` | 同簇再次外化会与已有组件 id 冲突，`harness.add` 抛异常整轮挂掉 |
| `scripts/component_accept.py` | 重写：支持候选**列表**、`--repeats`、聚类 bootstrap、`--max-regression-rate`（默认 5%）、`--require-dev-sel`、**接受后写 `harness.json`（H1）** | 原来只吃单个候选（而 probe 写的是 list，会直接崩）、`max_regression=0` 在 k=1 下几乎必然拒绝、且**不产生 H1**，四格评测无从谈起 |
| `scripts/round_harness_probe.py` | `--use-synthesizer`（教师把簇内帮助泛化成组件）；每候选另存 `candidate_<id>.json` | 原来不传 synthesizer，候选文本就是某条 L3 帮助的清洗版 |
| `scripts/round_diagnose.py` | 新增 `--panel / --kappa-max / --selection / --full-ladder / --export-all-levels / --verify-all-levels / --continuation-extra / --iterative / --max-fix`；写 `state_routes.json`；路由显式传 `allow_unmeasured_externalize` | 让协议 §4 的全阶梯运行可以直接落到脚本上；否则 `route()` 默认改动会让 probe 永远 0 候选 |
| `scripts/rollout.py` | `_one(..., harness_dict)` + resolver | 与 `RolloutBackend` 口径一致 |
| `tests/test_harness.py` | 更新 `hook_spec` 断言（多了 `max_fires`），新增 task_features 用例 | 行为是**故意**修的：原实现丢字段 |
| `msh/round.py`（补） | 新增 `_carry_profile()`，并在路由后调用 `profile.end_round()` | `end_round` 此前**在整个 round 流水线里从未被调用**（只有 `route_compare.py` 和一个单测调过），画像的跨轮 `history` 永远是空的——而关系②的学习曲线、剪枝与"重试被拒组件"都靠 $\bar\kappa^{(1:t)}_c$ 的历史触发 |

## 9. 仍然没做的（按影响排序）

1. **vLLM 采样 seed**：`VLLMStudent` 请求仍不带 seed，"同一组随机种子"在教学 G 的配对评测里做不到；这是 G 阶段的前置条件。
2. **`pipeline.evaluate` / `should_stop`** 仍是两格与 harness 增益；四格与 $I_t$ 现在由 `scripts/eval_matrix.py` 承担，round runner 里还没接。
3. **增量落盘只做了 repairs**：`round_diagnose` 的 rollout 结果、`eval_matrix` 的 per-task 结果仍按 cell 写。
4. **`round_train.py`** 没有 `--arm/--seed/--lr`；臂的训练建议直接用 `build_arms.py` + `train_sft.py`（配方一致即可）。


---

## 10. 第三轮补齐（阻塞级缺口，来自 `raw_pipeline_gaps.md` 全文）

| 文件 | 改动 | 为什么（阻塞了什么） |
|---|---|---|
| `msh/infopolicy.py` | `reference_solution` 现在在 `compiled_solution.py` **缺失**时也回退到 `solution.py`（原来只有"文件存在但去 canary 后为空"才回退） | 集群的回退只覆盖了空文件；文件不存在时仍是 `FileNotFoundError` → 该状态整条 `status="error"` |
| `msh/sft_data.py` | `select_clean_repairs` 现在消费 `verify.help_in_history`（原来算了没人用） | 拼接历史里仍引用被删掉的帮助时，训练会教模型依赖部署时不存在的提示（proposal §4.6"提示残留"） |
| `msh/counterfactual.py` + `msh/worker.py` + `msh/repair.py` | 续写子进程现在接收 `harness_suffix` / `hook_spec`；`Repairer(hook_spec=…)`；`verify_spliced` 也带 `obs_hook` | 原来 Q̂ 在 H0 下测、部署在 H_t 下跑；一旦有 H1（尤其 hook 组件），重放必然 `replay_mismatch` → 全部修复被判 `skipped_replay` → 静默退化成 warm-only |
| `scripts/export_sft.py` + `msh/sft_data.py` + `msh/arms.py` | `_initial_messages(..., harness=…)` 用 resolver 按真实 instruction 解析；训练数据在 **H_t** 下构建 | §5.5"在 H_t 下生成数据、删同簇组件文本"此前是空转（`clean_sft_record` 永远 `removed=[]`） |
| `msh/backends.py` | `RolloutBackend(out_dir=…)`：每完成一题立即落盘、已存在则重载（**按 alias × harness × seed 分目录**，避免不同臂/不同 harness 的轨迹混用）；`rollout_repeats(out_dir=…)` | stage A 原来全内存，6h 作业在 5h 被杀就全丢；而且 **PSP / Harness-Zero 等外部基线需要失败轨迹目录**，B2 目前一个都跑不了 |
| `msh/students.py` | `VLLMStudent(seed=…)`（默认读 `MSH_VLLM_SEED`）并把 `seed` 传给请求；`student(..., seed=)`；`_rollout_one` 传 AppWorld 的 seed | 原来采样完全不可复现，"3 个 seed"其实是 3 次无种子采样，配对 CI 里混着采样噪声 |
| `msh/stats.py`（新） | `holm_bonferroni` / `adjust_comparisons`；`eval_matrix` 增加 `--primary` / `--alpha`，次要对比自动校正 | 协议要求预注册一个主对比 + 次要对比做多重比较校正 |
| `msh/backends.py` + `scripts/round_train.py` | `SubprocessTrainingBackend(seed, lr, batch_size, grad_accum, arm)` 并透传给 `train_sft`；`model_update.json` 里写 arm/seed/lr | 原来所有轮固定 `seed=20261214, lr=1e-4`，训练种子无法从 round 层控制（协议要求训练 seed 与 rollout seed 分离） |
| `scripts/round_diagnose.py` | `--rollout-dir`（落盘+续跑）、`--teaching-json`（下一轮诊断用上一轮的 G）、把 harness 的 `prompt_suffix/hook_spec` 传给修复后端 | G 的产物此前不会影响下一轮；修复仍在 H0 下跑 |
| `scripts/eval_matrix.py` | `--rollout-dir`（落盘+续跑） | 同上 |
| 9 个 `.slurm` | 两个 resume/replay 脚本补 `MSH_STUDENT=vllm` + `MSH_VLLM_MAX_TOKENS=512`；`b2_*`/`eval_matrix`/`round_cycle*`/`g1_rollout`/`smoke_full_chain` 统一 `MSH_VLLM_MAX_TOKENS=512`；`b2_warmstart.slurm` 删掉 `rm -rf "$OUT_ROLL"` | 生成预算不一致会让 θ0 基线与 2×2 的 cell 不可比；`rm -rf` 直接摧毁 resume 能力 |
| `tests/test_protocol_20261218.py` | +6 项（Holm 校正、primary 豁免、`help_in_history` 过滤、参考解回退、rollout 续跑重载） | 31 项全通过；全量 `96 passed / 13 skipped` |

### 这一轮之后仍然没做的

1. **`pipeline.evaluate` / `should_stop` 仍是两格**（四格与 $I_t$ 由 `scripts/eval_matrix.py` 承担，round runner 未接）。
2. **簇 id 跨轮对齐**（`build_catalog` 每轮从零贪心分组）。
3. **`ArtifactStore` 的输入/产物 sha256 与 `stage_*.done`**（我只做了 rollout 与 repairs 的增量落盘）。
4. **`probe_repair_nll.py` 的 held-out 模式**、**`compare_repairs.py` 的面板一致性与 CI**、**`collect_psp/hz` 的 split 过滤与 replay-clean 门**、**`audit_custom_generators` 读运行时题面**。
5. **`round_teach.py` 还没传 `min_states=20`**（`TeachingEvolution` 已支持）。
6. **共享采样版的教学评测**：`TeachingEvaluationBackend` 仍对每个版本重跑完整修复；`full_ladder/export_all_levels` 已经具备"一次采样、多模板复用"的条件，但还没接。
