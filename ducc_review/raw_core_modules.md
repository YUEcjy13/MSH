<!-- subagent raw, 2026-12-18T02:45:33.658Z -->

已读完全部 35 个模块 + 两份方法文档 + `scripts/{rollout,evaluate,export_sft,repair_demo,train_sft}.py`（因为 `backends.py`/`sft_data.py` 直接依赖它们）。以下结论全部基于实际读到的代码。

---

# 一、高危问题清单（P0）

### P0-1 2×2 交互项根本没有实现，`I_t` 永远算不出来
- **位置**：`msh/pipeline.py:242-250`、`msh/evaluation.py:20-22`、`msh/round.py:160-163`
- **问题**：`MSHPipeline.evaluate` 只跑了两格 `J(θ_t,H_t)` 和 `J(θ_t,H_0)`，`evaluation.interaction_term` 在整个仓库里**没有任何调用点**（已 grep 确认）。proposal 第 114 行定义的
  `I_t=[J(θ_{t+1},H_{t+1})-J(θ_t,H_{t+1})]-[J(θ_{t+1},H_t)-J(θ_t,H_t)]`
  需要 4 格，其中 `J(θ_{t+1},H_t)`、`J(θ_t,H_{t+1})` 两格从未被评测。更糟的是 `evaluation.TwoByTwo` 的字段名 `theta_h0/theta0_h0` 会诱导使用者填**基线** H0/θ0，而公式里必须填**上一轮** H_t/θ_t——两者只有在 `H0:=H_t, θ0:=θ_t` 时才等价。
- **影响**：论文主 claim（"两方更新互相放大"）没有数据支撑；`should_stop`（`pipeline.py:253-258`）用的 `delta` 是 `J(θ,H)-J(θ,H0)`，即 **harness 增益**而非联合性能，H 增益 ≤0 连续两轮就停机，模型还在涨也照停。
- **建议**：`evaluate()` 改为接收 `(theta_path, theta_prev_path)` 并跑 4 格；`RoundEval` 增加 `interaction` 字段；`should_stop` 改用 `J_theta_H` 的配对 CI；`TwoByTwo` 字段改名 `theta_next_h_next / theta_next_h_prev / theta_prev_h_next / theta_prev_h_prev`。

### P0-2 L4 教师动作从未被泄漏审计（proposal 明文要求）
- **位置**：`msh/ladder.py:141-159`（`make_help` 只对 L2/L3 调 `audit_help`）、`msh/repair.py:213-220`（`lr = LevelResult(4, None, True, 1, 0)` 硬编码 `audit_ok=True`）
- **问题**：`infopolicy.audit_help` 的 docstring 第 80 行自己写着 "level 4 actions may compute values but still must not hardcode new ones"，但 `audit_help` 的唯一调用点是 `ladder.py:158` 和 `scripts/collect_psp.py:67`，**L4 路径一次都没调**。locator prompt（`ladder.py:43`）只是用自然语言要求 "must not hardcode values the agent has not yet observed"，没有任何代码校验。
- **影响**：教师替换步可以把参考解里的具体值（id、金额、邮箱）硬编码进 `a*`，该步随后被 splice 进 SFT 数据（`splice.py:45-55`）并作为 k* 的监督目标。学生学到"凭空写出没见过的值"。这是 train 侧的真实泄漏通道，且 `leak` 计数（`teaching_eval.py:43`）只看 `audit_ok is False`，L4 永远不计入。
- **建议**：在 `repair.py:218` 之前对 `chosen.replacement` 调用 `audit_help(task_id, replacement_text, visible_context, level=4)`，`visible_context` 用 `ladder.py:157` 的同款构造；`audit_ok=False` 时把该 level 记为 `leaked` 并禁止选它（同时保留 `est4` 供 `multi_step` 判定）。

### P0-3 "rolled_back" 只是一个标签，状态已经被改掉了
- **位置**：`msh/round.py:145-158` 与 `msh/round.py:175-177`；`msh/pipeline.py:203`
- **问题**：`run_round` 在第 150/156 行就把 `state.harness = harness.harness`、`state.teaching = teaching.version` 写进状态，到第 175 行才做 `accepted = model.accepted and harness.accepted and teaching.accepted`，第 176 行只把 manifest 标成 `"rolled_back"`，**没有任何回滚动作**。而且 `update_harness` 结尾 `return HarnessUpdate(harness, True, events)`（`pipeline.py:203`）把 `accepted` 硬编码为 `True`——harness 的接受门是空的。
- **影响**：设计文档 §6 "没有通过接受规则的改动不得进入下一轮" 完全失效。教学 harness 被拒的版本照样进 `state.teaching`；harness 组件永远"被接受"。
- **建议**：`run_round` 里在 `update_*` 返回后先判 `accepted`，不通过就保留旧 `state.harness/teaching/theta_path`（`update_model` 已经正确返回旧 theta，照抄即可）；`update_harness` 的 `accepted` 应为 `all(e["accepted"] for e in events if "accepted" in e)`，且无事件时为 `False`（未验证不等于通过）。

### P0-4 外化组件的泄漏审计只查正则，不做 §3.3 要求的四项审计
- **位置**：`msh/externalize.py:183-204`（`audit_component_text`）、`msh/externalize.py:231-296`（`propose`）
- **问题**：`propose` 直接把 `rec.representative_help()`（即教师在 L3 档写的帮助文本，而 L3 prompt `ladder.py:57-69` **明确允许教师读参考解**）清洗后当成部署组件文本。`audit_component_text` 只查邮箱/长数字/task-id/金额/privileged 词，既不调 `audit_help`（"学生没见过的值" + "测试断言改写"），也不检查实体名。设计文档 §3.3 第 4 步要求"不能含参考解具体值、测试断言、学生未见过的实体"。
- **影响**：参考解衍生的任务特定知识被固化成部署期组件，部署时学生看不到参考解却能"蒙对"，正是 §3.1 "部署语义"要排除的情形。
- **建议**：`propose` 里在 `audit_component_text` 之后加 `audit_help(task_id, text, visible, level=3)`，其中 `visible` 由 `rec.evidence` 的 `failure_signature` + help 样本拼成；不通过则 `audit_ok=False`。同时对 `TeacherComponentSynthesizer` 返回的 text 走同一审计（现在只走 `audit_component_text`）。

### P0-5 失败面板的截断是不确定的（注释却写"deterministically"）
- **位置**：`msh/backends.py:67-71`（`as_completed`）、`msh/pipeline.py:75-77`
- **问题**：`RolloutBackend.rollout` 用 `as_completed` 收集，输出顺序取决于进程完成顺序；`diagnose` 随后 `failures[:max_failures]` 取前 N 个。注释写的是 "cap it deterministically (manifest order)"，实际不是。
- **影响**：`MSH_MAX_REPAIR_FAILURES` 一开，每轮的诊断面板、簇构成、路由、SFT 数据全部不可复现。
- **建议**：`rollout` 返回前按 `task_id` 排序（或按提交顺序 `ex.map`），`diagnose` 里再 `failures.sort(key=lambda t: t.task_id)`。

---

# 二、高危问题清单（P1）

### P1-1 配对 bootstrap 的重采样单位是 task，不是 scenario（与 proposal 三处冲突）
- **位置**：`msh/search.py:25-39`（`paired_bootstrap_ci` 按 index 重采样）；调用点 `msh/component_eval.py:37`、`msh/teaching_evolution.py:116`、`msh/evaluation.py:54`
- **问题**：proposal 第 521/655/955 行都要求"**按场景**配对 bootstrap"。`scripts/evaluate.py:83-105` 的 `_bootstrap` 确实是按 scenario 重采样的，但接受门用的 `search.paired_bootstrap_ci` 是按 task。同场景的 3 个 task 高度相关，task 级 bootstrap 会**低估** CI 宽度 → 接受门偏松。
- **附带**：`dev_sel` 只有 30 task / **10 scenario**（`manifests/splits_manifest.json`），按 scenario 重采样时 CI 会非常粗。proposal 第 655 行要求"P1 先估噪声，再按 80% 功效算最小可检测效应"，代码里没有任何功效/噪声估计的落点。
- **建议**：`paired_bootstrap_ci` 增加 `groups: list[str] | None`，按 group 重采样；`compare_outcomes` 传入 `_scenario(task_id)`；在 `RoundConfig` 里加 `min_detectable_effect` 并在 manifest 里记录。

### P1-2 κ̄ 的比较用了各自不同的覆盖子集——正是 proposal 点名要避免的偏差
- **位置**：`msh/teaching_eval.py:44-45`、`msh/teaching_evolution.py:32-34,145-146`
- **问题**：proposal 第 501 行："比较 κ̄ 时只用两个版本**都**覆盖的轨迹，否则多修了几条难题的版本会被误判为提示更重"。代码里 `kappa_bar = mean(kappas)` 只对**本版本覆盖**的状态取平均；`per_state_scores` 把未覆盖记为 `0.0`，把"未覆盖"和"覆盖但 κ 极大"混为一谈。更不一致的是 `TeachingEval.objective()`（`coverage - λ·mean(κ|covered)`）与 CI 检验用的 `mean(per_state_scores)`（`= cov - λ·sum(κ)/n`）**分母不同**，所以 `TeachingEvent.old_objective/new_objective` 记录的数字和实际判定的量不是一回事。
- **建议**：`evaluate_repairs` 额外返回 `state_ids` 和 `covered`；`TeachingEvolution.accept` 只在 `covered_new & covered_old` 上比较 κ̄，覆盖率差单独做配对检验；`objective()` 改成与 `per_state_scores` 同口径，或直接删掉 `objective()` 只报 CI。

### P1-3 教学版本的配对只校验长度，没有 state id；且"同一组随机种子"没做到
- **位置**：`msh/teaching_evolution.py:112-115`、`msh/backends.py:209-217`
- **问题**：`accept` 只查 `new.n_states == old.n_states` 和列表长度。若两个版本的 repair 结果顺序不同（并行后端、失败重试），配对就是错的。另外 proposal 第 824 行要求 "G 与 G' 在同一批轨迹、**同一组随机种子**下各跑一遍"，而 `TeachingEvaluationBackend.__call__` 每版本都重跑 `repair(tr)`，vLLM 采样无 seed，counterfactual 的 n 次续写也只固定 `traj.seed`（`counterfactual.py:93`）而采样本身随机 → 两个版本看到的样本不同，配对 CI 里混入了采样噪声。
- **建议**：`TeachingEval` 加 `state_ids: list[str]`，`accept` 校验逐位相等；给 vLLM 请求加 `seed`（`VLLMStudent` 目前完全没传 seed），并让 `Repairer` 接受一个 `sampler_seed` 透传到 worker。

### P1-4 教学 harness 的诊断来自 train，接受却在 dev_val
- **位置**：`msh/pipeline.py:213`（`diag = diagnostics_from_repairs(diagnosis.repairs, ...)`）
- **问题**：`diagnosis.repairs` 是 `diagnose` 阶段在 **train** 上的修复结果，而 `evaluate_fn`（`pipeline.py:222-223`）在 **dev_val** 上评测。提议器看着 train 的失败模式改模板，却在 dev_val 上被判接受与否。
- **附带**：`diagnose_fn`（`pipeline.py:216-217`）忽略 version 参数，`diag` 一轮内算一次、3 次提议共用，第一处模板被接受后反思材料就过期了。
- **建议**：`TeachingEvaluationBackend` 已经存了 `last_repairs`（`backends.py:216`，目前无人用），把 `diagnose_fn` 改成读它；并在 `update_teaching` 里把 `old_eval` 对应的 repairs 传进去。

### P1-5 簇画像每轮重建，丢掉 ext_gain/components/retention → 二次外化 → 组件 id 冲突崩溃
- **位置**：`msh/cluster.py:170-178`（`to_stats` 不拷贝 `ext_gain/ext_gain_ci/components/retention/history`）、`msh/pipeline.py:86-87`、`msh/profile.py:124-139`、`msh/externalize.py:299-301`、`msh/harness.py:163-166`
- **链条**：
  1. `to_profile()` 每轮新建 `ClusterStats`，`ext_gain=None`；
  2. `profile.route()` 走 `not gain_known` 分支（`profile.py:135`）→ 上轮 Ĝ^ext<0 被拒的簇这轮又被判 externalize；
  3. `_component_id(cluster, kind)` **不含 round_index**，同簇同 kind 得到同一个 id；
  4. `harness.add(hc)` 遇到已存在（哪怕已 prune）的 id 直接 `raise ValueError`。
- **影响**：第 2 轮起，同一簇再次外化就会抛异常，整轮挂掉（`update_harness` 无 try/except）。
- **附带**：`build_catalog` 每轮从零重建，贪心分组依赖输入顺序 → **簇 id 跨轮不稳定**，`comp.cluster` 在下一轮的 catalog 里可能查不到，`update_harness:191` 的剪枝路径和 `ComponentArchive.retryable(cluster=...)` 都会静默失效。
- **建议**：`_component_id` 加 `round_index`；`ClusterStats` 增加 `prev` 字段从上一轮 profile 继承 `ext_gain/components/retention`；`harness.add` 改为"同 id 且 active 才报错"；`build_catalog` 支持传入上一轮 catalog 做 id 对齐（按 category + 代表 help 的 Jaccard 匹配）。

### P1-6 `hook_spec` 丢掉了 `max_fires`，`prompt_suffix`/`hook_spec` 全部不传 instruction
- **位置**：`msh/harness.py:212-227`（`hook_spec` 只输出 id/pattern/note/after）、`msh/harness.py:143-158`、`msh/externalize.py:282`（`max_fires=3`）
- **问题**：
  - `RecoveryRule` 有 `max_fires` 字段，但 `hook_spec` 不传 → `RecoveryRule(**r)` 用默认 `0`（=无限）。`externalize.py:282` 设的 `max_fires=3` 被静默丢弃，组件可以在一条轨迹里刷屏。
  - `prompt_suffix(task_id)` 在**所有**调用点都没传 `instruction`：`backends.py:44`、`scripts/rollout.py:101`、`scripts/repair_demo.py:83`。于是 `Trigger.matches_task(task_id, "")` 的 hay 只有 task_id，任何基于 instruction 关键词的 `task_features` 触发器**永远不会命中**。
  - `hook_spec` 只查 `scope.matches`，完全忽略 `trigger.task_features` 和 `trigger.cluster`。
- **影响**：设计文档 §3.2 的"状态局部"和 §9 验收"不能出现全局无条件 prompt 规则"在部署路径上无法保证；`Scope` 实际上是死代码。
- **建议**：`hook_spec` 加 `max_fires` 和 `task_features`；`DeploymentHarness` 提供 `apply(task_id, instruction)` 统一产出 `(suffix, hook_spec)`，三个调用点全部改用它；给 `RecoveryHook.__call__` 加 `task_id/instruction` 参数做 task_features 过滤。

### P1-7 `build_catalog` 的 split 步骤会造出重复簇 id 并抛异常
- **位置**：`msh/cluster.py:341-358`
- **问题**：split 时 `cid = f"{rec.category}" if i == 0 else f"{rec.category}#split{i+1}"`。若被拆的簇 id 是 `pagination#2`，第 0 组的 id 会变成 `pagination`，而 `pagination` 通常已经存在 → `cat.add` 抛 `ValueError("duplicate cluster id")`。另外 split 在 merge 之后执行，拆出来的小簇**不会再按 n_min 合并**。
- **建议**：`cid = rec.id if i == 0 else f"{rec.id}#split{i+1}"`；split 后重跑一次 merge 循环。

### P1-8 成本账本把累积量当增量加（repair 侧是对的，pipeline 侧是错的）
- **位置**：`msh/pipeline.py:88-91`（`meter.as_dict()` 是累积）、`msh/round.py:117-118` → `msh/budget.py:52-61`
- **问题**：`Repairer` 正确用了 `_usage_delta`（`repair.py:97-111`，且有回归测试），但 `diagnose` 直接把 teacher 的**累积** meter 塞进 `cost["teacher"]`，`add_teacher_usage` 再累加 → 第 t 轮的成本包含前 t-1 轮的全部教师开销。
- **建议**：`diagnose` 入口取一次 `mark = meter.as_dict()`，返回 `Repairer._usage_delta(meter.as_dict(), mark)`（或给 `UsageMeter` 加 `snapshot/delta`）。

### P1-9 训练适配器每轮写同一个 adapter 目录，失败会污染上一轮的权重
- **位置**：`msh/backends.py:163-190`
- **问题**：`out_adapter = str(out_dir / "adapter")` 是固定路径。第 2 轮训练失败时返回 `theta_path=base_theta`，而 `base_theta` 正是第 1 轮写出的同一个目录——如果子进程已经写了部分 checkpoint，`base_theta` 就被污染了，且没有任何校验。
- **附带**：`build_round_data(..., max_steps=40)` 硬编码，忽略字段；`subprocess.run` 无 timeout。
- **建议**：`out_adapter = out_dir / f"round_{round_index}" / "adapter"`；训练前先 `shutil.rmtree`；给 `ModelUpdate` 加 `base_theta` 校验（比对目录 mtime/文件哈希）。

### P1-10 续写步数预算大于部署预算，Q̂/Cov 被系统性抬高
- **位置**：`msh/repair.py:143-145`
- **问题**：`_budget(k) = max(max_steps, k+1+15)`。原轨迹在 `max_steps=40` 失败，续写却允许跑到 `k+16`（k=39 时是 55 步）。于是一个"只因为步数更多才成功"的续写会被判成修复，`Cov`、`rep`、κ̄ 全部相对部署设置（`RolloutBackend.max_steps=40`）偏高，训练数据里也会出现 55 步的轨迹。
- **建议**：默认 `extra=0`（预算与 rollout 对齐），把 `extra` 做成显式配置并在 manifest 里记录；报告时同时给出两种预算下的 Cov。

### P1-11 HF scorer 默认路径算出的 κ 不是 KL(·‖π_θ)，且静默截断上下文
- **位置**：`msh/kappa.py:105-126`、`scripts/repair_demo.py:23-25,79`
- **问题**：`repair_demo` 默认 `--scorer Qwen3-0.6B --max-ctx 6144`。这有双重问题：(a) 打分模型和学生（Qwen3-4B）不是同一个分布，κ 的定义 `KL(π_acc‖π_θ)` 不成立（`students.py:5-6` 只对 api student 写了这条警告，HF scorer 没有）；(b) `ActionScorer.logprob` 在超长时做 `prefix[:head] + prefix[-(budget-head):]` 的 head+tail 拼接（`kappa.py:122-126`），这会破坏 chat template 结构，得到的 logprob 与 `π_θ(a|s)` 无关。`truncated_calls` 计数器**从未被任何代码读取**，`repair.py` 也不检查。
- **建议**：`ActionScorer.__init__` 里如果 `model_path` 与 `VLLM_MODEL` 不一致就 raise；`logprob` 截断时 raise 而不是静默（CPU 调试路径另开一个显式 flag）；`repair_demo` 默认改成 `--scorer-backend vllm`；把 `truncated_calls` 写进 `RepairResult.cost`。

### P1-12 `msh_kappa_per_token` 在非 κ 选择模式下存的是别的量，却下游当 κ 用
- **位置**：`msh/repair.py:255-265,286`、`msh/splice.py:43-44`、`msh/sft_data.py:59-60`
- **问题**：`kv` 在 `selection="dependence"/"rarity"/"level"` 时分别是 `dependence/mean_tokens`、`rarity`、`float(level)`，但第 286 行统一写进 `spliced.meta["msh_kappa_per_token"]`。`to_sft_record` 用它算 `w=exp(-κ/Tw)`，`export_repair_records` 又用它算 `rec["weight"]`。于是 `select_dependence` 等基线的 SFT 权重是 `exp(-dependence/Tw)`，与论文 eq.(3) 的 `exp(-κ/Tw)` 不同，基线对比不公平。
- **建议**：meta 里分开存 `msh_selection_key` 和 `msh_kappa_per_token`（后者始终写 `ke.kappa_per_token`，与选择模式无关）。

### P1-13 迭代修复的中间步在画像里完全消失
- **位置**：`msh/repair.py:293-355`、`msh/profile.py:95-108`、`msh/cluster.py:67-95`
- **问题**：`repair_iterative` 把每次强制修复的 `k_star/level/category/kappa` 记进 `iterations`，但 `profile.add` 和 `RepairEvidence.from_repair_json` 都只读 `chosen_level`/`levels`/`category`（=最后一次），`iterations` 被丢弃。结果：多步失败的每个决定性状态只被计一次，且归到最后一个簇；`kappa_max` 门（`repair.py:279`）只对最后一步生效，前面的高 κ 步不受约束。
- **建议**：`RepairEvidence.from_repair_json` 遍历 `iterations` 各生成一条 evidence；`profile.add` 同步；`repair_iterative` 返回前对整条链的 κ 做一次 `kappa_max` 判定。

### P1-14 `RolloutBackend` 少了 `max_tasks_per_child=1`
- **位置**：`msh/backends.py:67` vs `scripts/rollout.py:110`
- **问题**：`scripts/rollout.py` 明确用 `ProcessPoolExecutor(a.workers, max_tasks_per_child=1)`（注释说 AppWorld 的 IPython shell 和 freezegun 不是线程安全的），`RolloutBackend.rollout` 没有。同一个 worker 进程会连续跑多个 task，freezegun 的全局 patch、AppWorld 的模块级缓存、`os.environ["APPWORLD_ROOT"]` 都可能跨任务残留。
- **建议**：`ProcessPoolExecutor(max_workers=self.workers, max_tasks_per_child=1)`。

### P1-15 rollout 没有超时，异常被静默记成模型失败
- **位置**：`msh/backends.py:29-52`、`scripts/evaluate.py:40-44`
- **问题**：`counterfactual._continue` 有 `hard_timeout=720` 的硬杀（`counterfactual.py:63-64`），但 rollout 侧完全没有超时——一个卡死的 AppWorld episode 会永久占住一个 worker。更麻烦的是 `_rollout_one` 的 `except Exception` 造出一条 `success=False` 的轨迹，而 `_metrics` 的 `tgc = sum(task_ok)/len(split_ids)` 把"没跑成"和"跑失败了"都算 0 → **基础设施故障被计成能力不足**，直接进 `J` 和接受门。另外这条兜底记录把 `harness_id` 硬编码成 `"H0"`，arm 标签是错的。
- **建议**：`RolloutBackend` 加 per-task `wall_limit` + `ProcessPoolExecutor` 层面的 future timeout；兜底记录加 `meta["infra_error"]=True`；`_metrics`/`compare_outcomes` 区分 `error` 与 `fail`，并在 `RoundEval` 里报 `n_infra_errors`。

### P1-16 `route()` 覆盖 `deployable`，且在增益未知时放行外化
- **位置**：`msh/profile.py:116-143`、`msh/profile.py:79-87`
- **问题**：
  - `c.deployable = deployability(c.levels)` 每次调用都重算，会覆盖外部（D2–D4 审计）手动写入的值。
  - `elif c.deployable and (not gain_known or gain_ok)`：增益未知就外化。proposal 第 370 行要求 "Ĝ^ext_c 的置信区间大于 0"。注释解释了这是为了打破循环依赖，但结果是 **`defer` 几乎永不出现**（只要 D1 通过）。
  - `deployable_d1` 要求簇内**所有**已修复状态的 level 都是 2（`profile.py:87`）。一个 L1/L3/L4 状态就会让整个簇不可外化——而 L3 恰恰是最常见的高 κ 档。
- **建议**：`route()` 接受 `deployability` 覆盖参数并只在 `c.deployable is None` 时计算；把 `not gain_known` 改成显式的 `cfg.allow_unmeasured_externalize`（默认 False，实验里显式打开）；D1 改成"簇内 L2 占比 ≥ 阈值"而不是全称量词。

---

# 三、方法实现偏差（实现 vs proposal/设计文档）

| # | 文档要求 | 代码现状 | 位置 |
|---|---|---|---|
| M1 | §3.3 生成 1–3 个候选组件 | `return [cand][: self.max_candidates]` 永远 ≤1 个，`max_candidates` 是死参数 | `externalize.py:296` |
| M2 | §3.4 接受条件含"额外 token/延迟成本在预算内" | `decide` 的 `max_cost` 默认 `None` → 成本门从不生效；且 `comparison.ci` 为空时退化成点估计检验（`not comparison.ci and gain <= min_gain`） | `externalize.py:316-332`；同样问题 `pipeline.py:141` |
| M3 | §3.5 剪枝阈值 `δ_prune` 由 P1 噪声估计确定 | `should_prune` 默认 `delta_prune=0.0`（要求 CI 下界 ≥0），比设计严格但未参数化 | `externalize.py:334-347` |
| M4 | §3.6 用 H_t 生成内化数据，删同簇组件文本、**保留其他簇组件** | `RepairBackend` 根本没有 harness 参数（`backends.py:81-107`），修复全程在 H0 下跑；`sft_data.py:57` 调 `_initial_messages` 不传 `harness_suffix` → 训练数据里**任何**组件都不存在 | `backends.py:81-107`、`sft_data.py:57` |
| M5 | §5 分流用 Ĝ^ext CI 下界 | `round.py:136` 调 `profile.route(kappa_max)` 不传 `ext_gain`；且 `to_profile` 每轮丢弃 `ext_gain`（见 P1-5） | `round.py:136`、`cluster.py:170-178` |
| M6 | §4.2 教学 harness 每轮 3–5 次提议、一次只改一处 | 满足（`teaching_evolution.py:134-157`），但 `TeacherProposer` 每次都 `version+1`，被拒的提议与下一个提议共用同一个版本号，archive 里无法区分 | `teaching_evolution.py:246` |
| M7 | §11 F4 中间轮可用 10 题筛选、最终轮必须 30 题 | `pipeline.evaluate` 无任何题数/分层逻辑，永远全量 | `pipeline.py:242-250` |
| M8 | §9 "任意一轮可从 manifest 恢复" | `_snapshot`（`round.py:190-200`）不存 `catalog`、`archive`、`teaching_archive`、per-task rollout 结果；`ComponentArchive`/`TeachingArchive` 也没有在 `run_round` 里落盘 | `round.py:165-174` |
| M9 | proposal 12.6.5：m = "这一档采样的**动作**数" | `lr.n_sampled = self.m` 把"没产出 code block 的采样"（`repair.py:232-233` 丢弃）也算进 m，稀有度被高估 | `repair.py:229-237` |
| M10 | proposal 12.6.4 式(1b)：κ_ℓ ≥ κ_0 恒成立 | `max_levels_after_first=1`（`repair.py:61`、`backends.py:90`）在第一个成功档后只看 1 档，等于**把式(1b) 当成前提写死**，论文无法用默认配置检验式(1b)；且若 L1 成功但 κ_L1 > κ_max，本可能更优的 L2 永远看不到 | `repair.py:207-212` |
| M11 | proposal 655：每臂 ≥3 个训练种子 | `Repairer.random_seed` 只影响 `random_level`；rollout/vLLM 采样无 seed 概念，`RolloutBackend.seed` 只喂给 AppWorld | `repair.py:81`、`backends.py:58` |
| M12 | 设计 §10.2 建议两阶段接受（先 5–10 题筛，再全量） | 未实现；`ComponentEvaluator` 对每个候选都重跑一遍 H0 全量（无 base 缓存），成本随候选数线性增长 | `component_eval.py:47-61` |

---

# 四、次要问题（P2）

**可复现性 / 资源**
- `msh/counterfactual.py:63-74`：worker 被 `hard_timeout` 杀掉时不会执行 `shutil.rmtree`，`DATA_ROOT/experiments/outputs/msh_scratch/*` 会持续堆积（正常路径 `agent.py:209-210` 才清理）。
- `msh/counterfactual.py:85`：`estimate_q` 接受 `pool` 参数但函数体从不使用；`Repairer.workers`（`repair.py:76`）也从未传给 `estimate_q`，实际并发固定为 4。
- `msh/context.py:94-109`：`fit` 对 `keep` 从大到小逐个 `count()`，每次都可能触发真实 tokenizer → O(pairs²) 分词，40 步轨迹每步重算，单 episode 分词量可达千万级。另外当 `initial` 本身就超预算时，循环走完返回 `best=initial`（仍超预算），vLLM 会直接报错。
- `msh/llm.py:110-121`：`chat` 对**任何**异常都重试 8 次、指数退避到 60s。400（上下文超长、参数错误）这类确定性错误会白等约 5 分钟。
- `msh/artifacts.py:42-45,99`：`run_id` 只到秒级，`mkdir(exist_ok=False)` → 同一秒内同 tag 同 config 的两次启动会崩。
- `msh/kappa.py:230-266`：`VLLMScorer` 在 `prompt_logprobs` 缺失时回退到 `echo/logprobs` 路径，但 `_request` 里的 `max_tokens=1` 会让 echo 模式的返回长度与 prompt 不一致，`token_lps[-len(act):]` 的对齐没有校验。

**正确性细节**
- `msh/agent.py:174`：`if s.source != "teacher" and ...` —— teacher 来源的步骤**不做重放一致性检查**。L4 修复步的 replay 正确性因此不受 `verify_spliced` 保护（`splice.py:23-30`）。
- `msh/splice.py:25`：`verify_spliced` 用裸 `ReactCodeAgent()`（无 `harness_suffix`、无 `obs_hook`、`max_steps=30`）。任何在 H_t 下产生的轨迹都会被判 replay mismatch；`agent.py:169-173` 的注释已经指出过这个坑，但 `verify_spliced` 没跟上。
- `msh/component_data.py:31-43`：`strip_text` 用 `re.escape(v)` + IGNORECASE 在**整条消息**里搜组件文本，包括 observation 和代码块。一条通用规则短语（如 "check the pagination"）会把无关观测挖掉，污染训练样本。
- `msh/component_data.py:98-100`：assistant 内容被清空时 segment 被 drop，但对应的 user observation 消息仍保留，产生孤立 user turn。
- `msh/sft_data.py:60`：`rec["weight"]` 写了但 `scripts/train_sft.py:99` 只读 per-segment `weight`，record 级字段是死字段（`train_sft.py:13-14` 的注释说"applied by the data sampler later"，但仓库里没有那个 sampler）。
- `msh/search.py:176-198`：每轮都重新 `evaluate(parent)`（浪费一次评测；若 adapter 随机则配对 CI 无效）；`SearchResult.batch` 可能与 `archive.best()` 不是同一批评测（`search.py:199-200`）；docstring 声称有 schema 校验（`search.py:145`）但代码里没有。
- `msh/search.py:106`：`select_parent` 用 `next(iter(self.scores.values()))` 的长度当 n，候选分数长度不一致时 IndexError。
- `msh/cluster.py:272-295`：`infer_trigger_patterns` 会把 "error"、"Output"、"Traceback" 这类通用 token 选成触发器（只要在 60% 的观测里出现），拼成 `A|B|C` 的 OR 正则 → 组件退化成全局注入。没有触发率/特异度检查。
- `msh/cluster.py:157-168`：`trigger_patterns` 优先用 `e.trigger_pattern`，但 `RepairEvidence.from_repair_json:92` 读的 `meta["trigger_pattern"]` / `d["trigger_pattern"]` 在 `RepairResult` 里**根本不存在**（`repair.py:41-53` 无该字段），所以永远走 `infer_trigger_patterns` 推断分支。
- `msh/externalize.py:276`：`phase = "after_observation" if pattern else "start"`，但上面第 261 行已经保证 `pattern` 非空，这行是死分支。
- `msh/harness.py:120-129`：`Component.applies` 的 phase 兼容逻辑把 `after_observation` 映射到 `observation`，但 `prompt_suffix` 只会以 `phase="start"` 调用，`applies` 的第二个分支永远走不到。
- `msh/baselines.py:42-43`：`h0` 属于 `repair` family 但 `runner="none"`，`repair_kwargs("h0")` 返回 `{}`，会被当成"默认 MSH 配置"跑，需在 runner 层显式拒绝。
- `msh/profile.py:107-108`：`if lr and lr.get("help_text")` 只收集有 help_text 的档；L0/L4 的记录不进 `helps`，而 `cluster.py:131-132` 的 `helps`/`representative_help`/`signature` 也据此为空 → L0/L4-only 的簇 `signature()` 返回空集，Jaccard 定义为 1.0（`cluster.py:42-43`），会被错误地合并。

**统计口径**
- `msh/component_eval.py:36-38`：`gain` 用 `sum(c)/len(c) - sum(b)/len(b)`（未配对的边际差），而 CI 用配对 bootstrap。两者在 `common` 非全集时不是同一个量，`EvalComparison.gain` 与 `ci` 的中心不一致。
- `msh/component_eval.py:38`：`regressions = [t for t in common if cmap[t] < bmap[t]]` 是**逐 task** 判定，而设计 §3.4 要求"任一场景/簇的退化不超过 δ_reg"。单 task 二值翻转在 T=1 采样下噪声极大，`max_regression=0` 会把大量真实有效的组件拒掉；同时 `paired_bootstrap_ci` 在 30 task 上要 `ci[0]>0` 又几乎不可能通过 → 接受门处于"要么全拒、要么被多重比较的赢家诅咒选中"的两难。**建议**：dev_sel 上每 task 跑 k≥3 次取成功率，配对单位改 scenario，并对候选数做 Holm/Bonferroni 校正。
- `msh/teaching_eval.py:43`：`leak` 统计所有 `audit_ok is False` 的档，包括因 `missing_trigger_signature` 之类非泄漏原因被标 False 的记录（`externalize.py:269-270`），会虚增泄漏计数。

---

# 五、建议的修复顺序

1. **先修会崩的**：P1-5（组件 id 冲突）、P1-7（split 重复 id）、P0-5（面板不确定性）——这三条会让第 2 轮直接失败或不可复现。
2. **再修会污染结论的**：P0-2（L4 泄漏）、P0-4（组件审计）、P1-11（κ 打分模型/截断）、P1-12（κ 语义）、P1-2/P1-3（教学接受口径）、P1-1（bootstrap 单位）。
3. **然后补方法缺口**：P0-1（2×2/I_t）、P0-3（真回滚）、P1-4（诊断 split）、M4（H_t 训练一致性）、M10（式 1b 可检验）。
4. **最后是资源与卫生**：P1-9、P1-10、P1-14、P1-15、P2 各项。

需要我把其中某几条（比如 P0-1 的 2×2 改造，或 P1-1 的 scenario bootstrap）展开成具体补丁吗？