<!-- subagent raw, 2026-12-18T06:52:49.442Z -->

# MSH 代码审阅报告（只读，未修改任何文件）

**基线说明（重要）**：审阅期间工作区正在被另一进程实时修改（`git status` 在 14:37→14:44 之间从 3 个文件变成 8 个修改 + 2 个新增）。本报告的 file:line 一律指 **HEAD = c09fbcc（集群 12-18 请求所对应的已提交状态）**；涉及已被修改的 8 个文件（`msh/{evaluation,repair,search,profile,sft_data,splice,backends}.py`、`scripts/eval_matrix.py`）时，我另在第 8 节给出"未提交改动已覆盖/仍未覆盖"的状态。结论均基于实际读到的代码。

---

## 1. 外化候选 → dev_sel 配对接受 → H1 → 四格 → I_t

### 现状

**候选生成（能跑，但基本必然为空）**
- `scripts/round_harness_probe.py:43-57`：只对 `routing[cid]=="externalize"` 的簇调 `Externalizer.propose`，写 `harness_candidates.json`（**一个 list**）和 `harness_events.json`。
- `msh/externalize.py:231-296` `propose()`：`:232` `n_states < n_min` 直接返回空；`:244-245` 把 `prompt_rule` 强制改成 `check_hook`；`:261-274` 没有触发签名就返回 `audit_ok=False`；`:296` `return [cand][:max_candidates]` —— **每簇永远只有 1 个候选**（设计 §3.3 要求 1–3 个）。
- `round_harness_probe.py:40` `Externalizer(n_min=a.n_min)` **没传 synthesizer**，所以候选文本是 `rec.representative_help()`（`cluster.py:143-155`）的清洗版，不是设计 §10.5 默认的"教师合成"（`TeacherComponentSynthesizer` 在 `externalize.py:372-409`，无任何生产调用点）。
- 触发签名来自 `cluster.py:157-168` → `infer_trigger_patterns`（`:272-295`）：按 token 频次取前 3，**会把 `error`/`Output` 这类通用 token 选成触发器**，组件退化成全局注入；且 `need=max(2, …)` 要求 ≥2 个签名。

**接受检验（能跑，但口径错）**
- `scripts/component_accept.py:31-44`：读**单个** candidate JSON（`harness_candidates.json` 是 list，直接喂会崩），固定 H0 vs H0+candidate，输出 `accepted/reason` 到一个 JSON。**不写 `harness.json`、不更新 `ComponentArchive`、不产生 H1**。
- `msh/component_eval.py:37` 用 `paired_bootstrap_ci(c, b)`——**按 task 重采样，不是场景/族聚类**；`:38` 任何一题退化都进 `regressions`，而 `Externalizer.decide`（`externalize.py:316-332`）默认 `max_regression=0` → **一题退化即拒**。
- 统计上这几乎不可接受：dev_sel 84 题/19 簇、单 seed、要 CI 下界 > 0 且零退化。

**H1 与四格**
- **代码里不存在 H1 的构造步骤**：`harness.add` 只在 `pipeline.update_harness`（`pipeline.py:183`）里被调用，而 `MSHPipeline` 的唯一生产用途是 `round_diagnose.py:72-73` 的 `p.diagnose()`；`RoundRunner`（`round.py:114`）**没有任何脚本调用**（只有 `tests/test_full_framework_core.py:201`）。`harness.json` 只由 `round.py:151` 写。
- `pipeline.evaluate`（`pipeline.py:245-253`）只算 **两格** `J(θ,H0)`、`J(θ,H)`，且用的是**同一个 θ**（`state.theta_path`），`delta` 是 harness 增益；`should_stop`（`:256-261`）也用这个 delta，不是联合性能。
- `msh/evaluation.py`（HEAD 版 55 行）的 `interaction_term`/`TwoByTwo`/`paired_delta` **只有 `tests/test_evaluation.py` 在用**，无生产调用点。
- 所有 2×2 作业硬编码 `--harnesses H0`：`b2_full_round.slurm:85`、`round_resume_stage_c.slurm:48`、`b2_round_smoke.slurm:87`、`round_lr5e5_replay.slurm:54`。`round_cycle.slurm:94-97` / `round_cycle_pilot.slurm:107-110` 会在 `HARNESS_JSON` 非空时加进去，但那是**输入**环境变量，没有任何脚本产出它。

**外化为什么事实上恒为 0（不只是接受门严）**
- `profile.py:79-87` `deployable_d1` 要求簇内**所有**修复档位都是 L2；L0 修复很常见 → 整簇不可部署 → `route()`（`:116-143`）走 defer。12-18 那轮"3 个 internalize、其余 defer/unlocated"正是这个结果。
- `profile.py:135` 在外化收益未知时放行 externalize，与 proposal §5.2"Ĝ^ext CI 下界 >0"冲突；而 `ext_gain` 在整条链路里**从未被写回** profile（`pipeline.py:179-188` 只写 archive）。
- `pipeline.py:191-205` 的剪枝分支、`externalize.py:139-147` 的 `retryable()`（被拒候选重试）、`search.py:140-201` 的 `SearchEngine`（结构性搜索）**都没有调用点**。
- `harness.py:212-227` `hook_spec` 构造的 dict **丢掉了 `max_fires`**（`externalize.py:282` 设的 3 被静默变成 `RecoveryRule.max_fires=0`=无限）；`hook_spec` 也**不检查 `task_features`/`instruction`**，所以带 task feature 的组件仍会全局触发。`prompt_suffix`（`:143-158`）所有调用点都不传 `instruction`（`backends.py:44`），`task_features` 永不命中，`Scope` 是死代码。
- 组件 id 不含 round（`externalize.py:298-301`），第 2 轮 `harness.add` 会因重复 id 抛 `ValueError`（`harness.py:163-166`）。

### 缺口
1. 没有"H1 落盘"这一步：接受结果只是一堆 JSON，`eval_matrix` 拿不到 H1。
2. 没有四格与 I_t 的生产计算；`pipeline.evaluate` 结构上就缺 θ0。
3. 接受门与噪声量级不匹配（task 级 bootstrap + 零退化 + 单 seed）。
4. 修复全程在 H0 下跑：`RepairBackend`（`backends.py:81-112`）**没有 harness 参数**，`Repairer._context`（`repair.py:138-149`）用 `self.agent`（`harness_suffix` 默认空），`sft_data.py:57` 的 `_initial_messages` 也不传 `harness_suffix` → §5.5"在 H_t 下生成数据"目前是空转（`clean_sft_record` 永远 `removed=[]`）。
5. 续写子进程 `worker.py:25` `ReactCodeAgent(max_steps=…)` 同样无 harness/hook。

### 建议改法
- `scripts/round_harness_probe.py`：`Externalizer(n_min=…, synthesizer=TeacherComponentSynthesizer(ChatModel()))`；把 `harness_candidates.json` 拆成 `candidates/<id>.json`（或给 `component_accept` 加 `--candidates-json` 支持 list）。
- `scripts/component_accept.py`：新增 `--base-harness-json`（H_t 而非 H0）、`--repeats k`、`--groups scenario|family`；`compare_outcomes(base, cand, groups=…)` 走聚类 bootstrap；`Externalizer.decide(..., max_regression=<按噪声预设>)`；**接受时写 `round_XXX/harness.json`（H1）并 `ComponentArchive.save("component_archive.json")`**，把 `ext_gain/ext_gain_ci` 写回 `profile.json`。
- `msh/profile.py`：用 `deployable_d1_ratio`（或显式 D2–D4），并把"收益未测"与"收益为正"分成两个路由状态（`externalize_candidate` / `externalize`），别让未测量的候选冒充已接受。
- `msh/harness.py:212-227`：`hook_spec` 补 `"max_fires": c.trigger.max_fires` 并按 `task_features`+`instruction` 过滤；`_component_id` 加 `round_index`。
- `msh/backends.py:RepairBackend` / `msh/worker.py` / `msh/repair.py:_context` / `msh/splice.py:verify_spliced`：统一传 `(harness_suffix, obs_hook)`，让修复上下文、续写、复验与 rollout 用同一个 H_t。
- `msh/pipeline.py:evaluate`：改成四格（需要 `state` 里存 `theta0_path`），用 `msh.evaluation.two_by_two_report`；`should_stop` 改用 `J(θ,H)`。

---

## 2. round_teach 在 dev_val 失败集上进化 G

### 现状
- `scripts/round_teach.py` 全流程齐备：`:44-53` 从 `devval.json` 载入失败轨迹；`:61-68` 用 `TeachingVersion` 造 `Repairer` 并包成 `TeachingEvaluationBackend`；`:72` `diag = diagnostics_from_repairs(evaluator.last_repairs or repairs, …)`；`:84-88` `TeachingEvolution.step(..., max_proposals=3)`；`:89-94` 写 `teaching.json`/`teaching_eval.json`/`teaching_events.json`。
- `msh/teaching_eval.py:27-47` `evaluate_repairs`：per-state 分数 = 覆盖则 `1-λκ`，否则 `0.0`；`leak` 统计 `audit_ok is False`。
- `msh/teaching_evolution.py:109-120` `accept()`：`leak>0` 拒、`n_states` 不等拒、`per_state_scores` 缺失拒，然后 `paired_bootstrap_ci(new, old)` 要求 `ci[0] > min_gain`。

### 缺口
1. **配对不成立**：old/new 两次评估各自重新跑完整修复（`backends.py:209-217` 每次 `repair_factory(version)` 后对每条失败重跑），学生采样（`students.py:78-92` 无 seed）和教师采样都不固定 → `per_state_scores` 的逐位配对包含纯采样噪声，bootstrap 检验的是噪声。
2. **小样本必然拒**：dev_val 63 题里失败通常 10–30 条，per-state 分数大量为 0，`ci[0]>0` 几乎不可能（12-18 审阅已指出 E11"3 个 proposal 全拒是数学必然"）。没有 `insufficient_states` 出口。
3. **诊断不更新**：`diag` 只算一次（`round_teach.py:72`），`diagnose_fn` 对每个 proposal 返回同一个 diag（`:75-76`），被接受的编辑不会反映到下一次反思。
4. **成本**：`(1+max_proposals)` 次 × 全部 dev_val 失败 × 完整阶梯（m×n 续写）。`round_resume_stage_c.slurm:23-25` 默认 `TEACH_M=TEACH_N=2`、3h 上限。
5. **目标函数口径**：proposal §6.5 是字典序（先 Cov 再 κ），代码是标量 `Cov-λκ̄`（`teaching_evolution.py:32-34`），且 `kappa_bar` 只在覆盖状态上取均值。
6. **没接进 B2**：`b2_full_round.slurm` 完全没有 `round_teach`；`round_cycle*.slurm` 是 A 线（`APPWORLD_ROOT=$MSH/dataset/appworld`、无 `MSH_SPLITS_MANIFEST`）。`round_diagnose.py:69-70` 构造 `RepairBackend` 时**不传 `teaching_version`**，所以即使产出 `teaching.json` 也不会影响下一轮。

### 建议改法
- `TeachingEvaluationBackend`：改成"每条失败只跑一次定位+候选动作采样，模板只影响 help 文本"的共享采样（现在 `Repairer` 已有 `full_ladder/export_all_levels`，可一次采样、多模板复用），或至少固定 `random_seed` + 传 vLLM 采样 seed。
- `TeachingEvolution.accept`：加 `min_states`（默认 15）与 `insufficient_states` 返回值；bootstrap 传 `groups=`（场景/族）；λ 用协议里预注册的固定值。
- `round_teach.py`：`diagnose_fn` 改为每次从 `evaluator.last_repairs` 重算；`--max-proposals` 与 `--max-states`（S_val 子采样）写进 slurm。
- `round_diagnose.py`：新增 `--teaching-json` 并传给 `RepairBackend(teaching_version=…)`；B2 slurm 里 stage C 后调 `round_teach`，下一轮 stage A 传上一轮 `teaching.json`。

---

## 3. 多轮数据组成（warm-start / 本轮修复 / 历史修复 / 当前成功）

### 现状
- `msh/sft_data.py:80-98` `build_round_data`：`base = read_jsonl(warmstart_path)`（**固定文件**）+ `extra = export_repair_records(本轮 internalize 修复)`，`mix_records(base, extra, repeat)`。`b2_full_round.slurm:28,77-79` 每轮都用同一个 `b2_warmstart.jsonl`（38 条）。
- `scripts/round_train.py:38-72` 是唯一生产入口；`msh/backends.py:143-190` `SubprocessTrainingBackend` 组命令时只传 `--data/--out/--epochs/--max-length`（+`--model/--init-adapter`）。
- **本轮自然成功轨迹完全没落盘**：`pipeline.diagnose`（`pipeline.py:66-95`）只用 `trajs` 算 cost 和取失败；`round_diagnose.py:75-83` 只写 catalog/profile/routing/repairs/diagnosis。`RolloutBackend.rollout`（`backends.py:62-71`）把轨迹全放内存，**不写任何文件**。
- 历史修复：没有任何跨轮聚合代码。最接近的是 `scripts/mix_sft.py:19-46`（可传多个 `--extra`），但无去重、无 per-source 权重、无上限。
- 截断/训练视角：`make_repair_only`（`sft_data.py:147-176`）与 `make_repair_suffix`（`:179-222`）**只在 `scripts/build_round1_sft.py:56-61` 可用**，`round_train.py` 没有对应开关；`train_sft.py:34-53` 仍是 head+tail 截断（12-16 已确认会切掉决定性动作）。

### 缺口
1. 无 replay buffer / 无历史修复 / 无当前成功轨迹 → 每轮训练集几乎相同（38 + 3），正是 12-18 "24 状态只产出 3 条可训练修复"的根因之一。
2. **`kept=0` 静默退化成 warm-only**（HEAD 版）：`build_round_data` 无条件 `mix_records(base, extra)`，`SubprocessTrainingBackend` 只看 `returncode`，`accepted=True`；`model_update.json` 里只有 `data.kept/extra`，没有 arm 标签 → "MSH 轮"实际是 warm-only 续训而无人知道。
3. `export_repair_records` 硬编码 `rec["split"]="train"`（`sft_data.py:61`），`export_repairs.py:55`/`collect_psp.py:79`/`collect_hz.py:64` 同款。
4. 训练超参不可从 round 层控制：`round_train.py` 无 `--seed/--lr/--batch-size/--grad-accum`（`train_sft.py:213-224` 有，但 `SubprocessTrainingBackend:173-179` 不传）→ 所有轮固定 `seed=20261214, lr=1e-4`。
5. 记录级 `weight` 字段（`sft_data.py:60`）`train_sft` 并不读（只读 `assistant_loss[].weight`，`train_sft.py:99-100,168`）→ `--tw` 只影响 a* 那一段。

### 建议改法
- `build_round_data(..., history_paths: list[str] | None, successes_dir: str | None, arm: str, allow_empty: bool)`：历史修复按 task_id 去重后并入；当前成功轨迹从 rollout 目录导出（`weight=1.0`）；`kept==0` 且 `arm!="warm_only"` 时直接 `raise`/返回 `accepted=False, reason="no_trainable_repairs"`。
- `round_train.py` 加 `--arm {warm_only,msh,repair_unweighted,kappa_weighted,kappa_shuffled,…}`、`--seed`、`--lr`、`--view {full,repair_only,repair_suffix}`、`--history`（可重复）、`--successes-dir`，并把 arm 写进 `model_update.json` 与 `manifest.json`。
- `SubprocessTrainingBackend.__call__`：透传 `--seed/--lr/--batch-size/--grad-accum`，并在 `summary["extra"]==0` 时拒绝（除非 arm=warm_only）。
- `export_repair_records`：split 改为查 `load_split_map()`，未知标 `unknown` 并计数。

---

## 4. 对照臂基础设施

### 现状（逐臂）
| arm | 现状 | 证据 |
|---|---|---|
| warm-only | **无开关**。只能靠"传空 repairs"意外得到，且无标签 | `round_train.py:40,53` |
| repair-unweighted | **无**。权重恒为 `exp(-κ/tw)`（`tw=1`），无 uniform 模式 | `sft_data.py:60`、`splice.py:44,52` |
| κ-weighted | 有（`--tw`，`round_train.py:33`），但 tw=1 时权重 0.95–1.0，近似 no-op | `sft_data.py:60` |
| κ-shuffled | **全仓无实现**（grep 无 shuffle） | — |
| 固定 L0–L4 / random / dependence / rarity / level | 修复层已实现（`--fixed-level/--random-level/--selection`），但入口是 **A 线** `p2_arms.slurm`（`APPWORLD_ROOT=$MSH/dataset/appworld`、无 B2 splits、`SRC=runs/g1_rollout_train_sft_10scen`） | `repair_demo.py:33-43`、`p2_arms.slurm:22,33,38,82-100` |
| PSP-SFT / Harness-Zero | 采集脚本可跑（`collect_psp.py`、`collect_hz.py`），但：无 slurm、无 split 过滤（硬编码 `split="train"`）、无 replay-clean 门、无"部署侧去掉 hint/reviewer"的评测脚本 | `collect_psp.py:68-82`、`collect_hz.py:53-67` |
| 路由基线 | `route_compare.py:37-42` 只覆盖 4/6（缺 `fault_side`/`cove`，它们需要外部决策字典，无脚本产出）；只读 `*.repair.json` 目录，读不了 `round_diagnose` 写的 `repairs.json`（list） | `routing.py:47-80` |
| 汇总 | `compare_repairs.py:28-60` 只有均值表，**无配对 bootstrap/CI、无面板一致性校验** | — |
| 注册表 | `baselines.py:41-107` 是纯数据，无 warm_only/κ-shuffled/unweighted 条目，`runner="round"` 的 system 臂无实现 | — |

**共同阻塞**：P2/PSP/HZ 全部需要"失败轨迹目录"作为 `--src`，而 B2 的 `round_diagnose` **不落盘任何 rollout 轨迹**（见第 3 节）→ 这些臂在 B2 上目前**一个都跑不了**。

### 建议改法
1. 先让 `RolloutBackend` 落盘（`--rollout-dir`），`round_diagnose` 保存全部轨迹（成功+失败）。
2. 新增 `scripts/p2_arms_b2.slurm`：`APPWORLD_ROOT=$BASE/root_msh`、`MSH_SPLITS_MANIFEST=…splits_manifest_b2.json`、`--alias theta0`，`SRC` 指向 B2 失败目录。
3. 用一次 `Repairer(full_ladder=True, export_all_levels=True, verify_all_levels=True)` 共享采样建所有臂（工作区 `msh/arms.py` 正在做这件事），避免每臂重跑修复破坏配对。
4. `sft_data` 加 `--weight-mode {kappa,uniform,shuffled}`（shuffled = 在记录间随机置换 κ，保持权重分布）。
5. `compare_repairs.py` 加 `--require-same-panel`（task_id 集合一致才比较）+ 场景聚类 bootstrap CI。
6. `collect_psp.py`/`collect_hz.py`：加 `--splits train` 过滤与 replay-clean 门；补一个"部署去掉 hint/reviewer"的 `eval_matrix` 调用。

---

## 5. 统计基础设施

### 现状（HEAD）
- **聚类 bootstrap**：只有 `scripts/evaluate.py:83-105` `_bootstrap` 是场景级；`search.py:25-39` `paired_bootstrap_ci` 是**按 index/task**；`component_eval.py:37`、`teaching_evolution.py:116` 都用它。`evaluate.py:128-146` 的 `--compare` 分支用**整个 split 的场景**（不限制到 loaded 任务），与 `_bootstrap` 口径不一致，跨 arm 样本不等时会把"没跑的任务"当失败。
- `compare_evals.py:28-63` 只有转移计数，**无 CI**。
- **MDE / 功效 / 多重比较**：全仓无（grep `mde|power|bonferroni|holm|fdr` 零命中）。
- **seed**：训练 seed 存在（`train_sft.py:219,319`）但**没有从 round 层透传**；rollout seed（`RolloutBackend.seed`、`agent.py:164`）**只喂给 `AppWorld(random_seed=…)`**；`VLLMStudent.__call__`（`students.py:78-92`）请求体**无 `seed`**，所有 slurm 的 `vllm serve` 也**无 `--seed`** → 学生采样完全不可复现，"3 个 seed"实际是 3 次无种子采样，配对比较里混入采样噪声。
- 单题单次：没有任何 `--repeats`（HEAD 版 `eval_matrix.py:42-53` 每 cell 跑一遍）。

### 缺口
接受门（组件、G、模型）与噪声量级不匹配；primary metric / 样本量 / MDE / 多重比较都没有预注册实现；训练 seed 与 rollout seed 未分离（前者固定、后者不可控）。

### 建议改法
- `msh/search.py:paired_bootstrap_ci` 加 `groups` 参数（工作区已加），并让 `component_eval.compare_outcomes`、`teaching_evolution.accept`、`evaluate.py` 全部传场景/族标签。
- 新增 `msh/power.py`（工作区已加：`mde_from_se/paired_se_binary/required_tasks/required_repeats/decompose_variance/noise_report`），并在 `eval_matrix` 输出里落 `noise_report`。
- 多重比较：新增 `msh/stats.py::holm_bonferroni(p_values)`，在 `compare_repairs`/`eval_matrix` 汇总处统一校正，并在 manifest 记录家族数。
- seed 分离：`round_train.py --seed` → `SubprocessTrainingBackend` → `train_sft --seed`；`RolloutBackend` 传 `--rollout-seed`；`VLLMStudent.__call__` 加 `seed=`（vLLM OpenAI 接口支持），slurm 的 `vllm serve` 加 `--seed`；每个 cell 记录 `(train_seed, rollout_seed, vllm_seed)`。
- `eval_matrix.py --repeats k`（工作区已加），并把 `k` 写进协议表（用 `power.required_repeats` 算）。

---

## 6. 失败面板分层与跨轮重复

### 现状
- `msh/pipeline.py:72` `trajs = sorted(trajs, key=lambda t: t.task_id)`；`:74` `n_failures_total`；`:78-80` `MSH_MAX_REPAIR_FAILURES`（`b2_full_round.slurm:22` = 24）截断。**"确定性"只指截断顺序稳定**，失败集合本身随无种子采样变化。
- 面板 = **按 task_id 排序取前 24**。`b2_full_train.txt` 是 174 条 = 58 场景 × 3，排序后前 24 个失败集中在最早的 ≤8 个场景 → 场景聚类 bootstrap 只有 ≤8 个簇，功效极低。
- **无任何分层**：`app`/`difficulty`/`capability` 元数据在本仓库里不存在（`manifests/` 只有 splits + b2_*.txt；`extension/appworld-dev/` 只有生成器与 README）。`scripts/rollout.py:21-45` 有 `per_scenario/rotate_tasks`，但只用于 rollout 选题，面板没用。
- **跨轮**：面板每轮由该轮 rollout 重新决定（θ 变了失败集就变），但既没有"同一状态不跨轮重复"的约束，也没有"每轮重采样"的显式策略；面板 task_id 只能从 `repairs.json` 反推。
- **画像不跨轮**：`cluster.py:193-197` `to_profile()` 每轮新建 `HelpProfile`/`ClusterStats`（丢 `ext_gain/components/retention/history`）；`HelpProfile.end_round()`（`profile.py:127-131`）**只有 `route_compare.py:21` 和测试调用** → 没有学习曲线，剪枝/重试也无历史可依。
- `pipeline.py:83-88` 修复循环**没有 per-task try/except**：`VLLMScorer.logprob` 超长 `raise`（`kappa.py:237-241`）、缺 ground_truth 文件、教师 JSON 失败都会**整轮崩掉且已完成的 repair 全丢**（`round_diagnose.py:75-83` 最后一次性写盘）。

### 建议改法
- `pipeline.diagnose` 增加 `--panel-file`（显式 task_id 列表，跨轮固定/轮换由协议决定）与 `--panel-strategy stratified`（按 `app×difficulty×capability` 分层轮转；元数据需从集群侧 manifest 引入，例如 `b2_task_manifest.json`）；把 `panel_task_ids`、`n_failures_total`、`panel_rule` 写进 `diagnosis.json`。
- 修复循环加 `try/except` → `status="error"` 记录 + 增量写 `repairs_partial.json`；κ 超长时退化为 `kv=float(level)`（`repair.py:294-295` 已有该 fallback）而不是 raise。
- `catalog.to_profile` 改为**合并**上一轮 profile（保留 `history/ext_gain/components/retention`），并在 `run_round` 里调 `end_round(kappa_max)`。

---

## 7. 落盘 / 可恢复

### 现状
- `msh/artifacts.py`：`config_hash`（`:37-39`）+ `code_commit`（`:25-34`）写进 manifest；`write_json` 用 tmp+`os.replace` 原子写（`:111-117`）；`add_round/finish_round`（`:131-145`）。**没有输入文件哈希**（warmstart jsonl、adapter、task 列表、harness/teaching json）、没有产物 sha256。
- **stage A 不可恢复**：`RolloutBackend.rollout`（`backends.py:62-71`）全内存；`round_diagnose.py:75-83` 末尾一次性写 5 个文件。6h 作业在 5h 被杀 = 全丢（12-18 那轮 stage C 被取消时，stage A/B 产物幸存只是因为已写盘）。
- stage B：`SubprocessTrainingBackend` 直接 `subprocess.run`（`backends.py:181`），`train_sft` 有 `--resume` 但没传；无 checkpoint 选择记录。
- stage C：`round_devval.py:41-54` 先存轨迹再写 `devval.json`（rollout 本身不增量）；`eval_matrix.py:52` 按 cell 写（HEAD 版无 resume，cell 内被杀则整 cell 丢）。
- slurm：33 个脚本的 `MSH=` 与日志路径全硬编码；`b2_warmstart.slurm:50` `rm -rf "$OUT_ROLL"` 直接摧毁 `rollout.py:111` 的 resume 能力；`round_resume_stage_c.slurm:12-16` 与 `round_lr5e5_replay.slurm:15` **仍缺 `MSH_STUDENT=vllm`**（P0-D 只修了 `students.py` 的断言）；`b2_full_round.slurm` 是 `-p gpuB` + `MSH_PROXY=""`，与 progress 里"gpuB 无教师 DNS"的记录需要核对；`--time=06:00:00` 对"174 rollout + 24 修复(m=n=2) + SFT + 63 dev_val + 2×84 dev_sel"偏紧（A 线 E4 同规模 m=n=2 用了 5h35）。
- 生成预算不一致：`MSH_VLLM_MAX_TOKENS` 只在 `g1_eval/p1*/p2_arms` 设为 512，`b2_*.slurm`/`round_cycle*`/`eval_matrix.slurm`/两个 resume 脚本**都没设**（`students.py:69` 默认 3000）。

### 建议改法
- `RolloutBackend.rollout` 改为"每完成一题落盘 + 跳过已存在"（或直接复用 `scripts/rollout.py` 的 per-task 文件 + `todo` 过滤）；`round_diagnose` 每修完一条覆写 `repairs_partial.json`。
- `ArtifactStore` 加 `write_json(..., sha256=True)` 与 `record_inputs([...])`（对 warmstart/adapter/task list/harness/teaching 算 sha256 写进 `manifest.json`）。
- 每个 stage 结束写 `stage_<name>.done` + 关键指标，`round_resume_*.slurm` 按 done 文件跳过；resume 脚本补 `export MSH_STUDENT=vllm`、`MSH_VLLM_MAX_TOKENS=512`。
- 训练阶段记录 `--resume`、checkpoint 路径与 `train_sft` 的最终 loss/步数到 `model_update.json`。

---

## 8. 复核集群 12-18 的四个修复（b835b1b / 4a7fed6 / cfcd5cb / eeea240）

| 修复 | 结论 | 依据 |
|---|---|---|
| `config.py:40` `DATA_ROOT` 跟随 `APPWORLD_ROOT` | **正确**。`setup_appworld_root()`（`:80-85`）与之自洽；`agent.py:210`/`repair.py:147`/`export_sft.py:48` 的 `rmtree` 也随之指向 B 线 root | `git show b835b1b` |
| `infopolicy.py:47-59` compiled→solution 回退 | **只覆盖"文件存在但去 canary 后为空"**。`compiled_solution.py` **缺失**时仍是 `FileNotFoundError`（`:52` 先 `read_text()`），扩展任务若不生成该文件，locator 仍会整条 `status="error"`。建议改成 `if (gt/"compiled_solution.py").exists()` + try/except。另：`_gt_dir`（`:32-35`）在**调用时**读 env，而 `DATA_ROOT` 在 **import 时**冻结，两者在"import 后再改 env"的场景会不一致 | 同上 |
| `repair.py` 写 `verify_spliced` | **方向正确，但 harness 用错**：`splice.py:23-30` 用 `ReactCodeAgent()`（H0、无 suffix、无 `obs_hook`）重放。B2 现在全是 H0 所以没问题；一旦有 H1（尤其 hook 组件，观测里带 `[Recovery note]`），重放必然 `replay_mismatch` → `select_clean_repairs` 把**全部**修复判成 `skipped_replay` → `kept=0` → 静默 warm-only（见第 3 节）。另外 `help_in_history` 字段算了但**没有任何地方消费** | `repair.py:291-294`、`sft_data.py:127-131` |
| `sft_data.py` clean 过滤 + `transfer_eval` | **正确**：`build_round_data:86-90` 调 `select_clean_repairs(..., allowed_splits={"train"})` 并把 `clean_filter` 写进 summary；`load_split_map:106` 补了 `transfer_eval`（补上后这些 id 会被判 `skipped_split`，符合预期）。**遗留**：`export_repair_records:61` 仍硬编码 `rec["split"]="train"`；`build_round_data` 在 `clean` 为空时仍照常训练 | `sft_data.py:80-98,101-116` |
| `students.py` raise | **正确但被上层吞掉**：`_rollout_one`（`backends.py:38-52`）用 `except Exception` 把 `student()` 的 `ValueError` 变成 `success=False, stop_reason="error"` 的轨迹 → 误配 `MSH_STUDENT` 时评测会**静默变成全 0**（不再静默用 API 学生，但仍不报错）。建议对配置类异常重新抛出，或在 `eval_matrix` 里对 `stop_reason=="error"` 计数并 abort | `students.py:133-137`、`backends.py:49-52` |
| `backends.py` `max_tasks_per_child=1` | **正确**（Python 3.11 支持）。注意它只加在 `RolloutBackend`；`counterfactual` 本来就是每续写一个子进程 | `backends.py:67` |
| `pipeline.py` 确定性面板 | **只做到"截断顺序稳定"**：`sorted(by task_id)[:N]`。失败集合本身因无种子采样而变；且按 task_id 排序 ≠ 分层（见第 6 节） | `pipeline.py:72-80` |
| **新引入/遗漏** | (a) 两个 resume slurm 仍缺 `MSH_STUDENT=vllm`；(b) `kept=0` 静默 warm-only；(c) `verify_spliced` 的 harness 口径；(d) `select_clean_repairs` 若因系统性 mismatch 把全部记录判 `skipped_replay`，`summary.clean_filter` 有计数但**没有告警/失败**；(e) 这四个修复**都没有回归测试**（`tests/` 里没有覆盖 `Repairer.verify`、`build_round_data` 的调用方、`max_tasks_per_child`） | — |

---

## 9. 工作区未提交改动（另一进程正在写，14:37–14:44）

已修改：`msh/{backends,evaluation,profile,repair,search,sft_data,splice}.py`、`scripts/eval_matrix.py`；新增：`msh/power.py`、`msh/arms.py`（248 行）。读到的内容与影响：

- **已覆盖**：`search.paired_bootstrap_ci(groups=)` + `bootstrap_report`（含 se/单侧 p/n_clusters）；`evaluation.two_by_two_report/task_groups/per_task_success/infra_error_count`；`power.py`（MDE/required_tasks/required_repeats/decompose_variance/noise_report/design_table）；`eval_matrix.py --repeats/--group-by/--n-boot/--allow-infra-errors` + 自动 2×2 与 I_t + infra error abort；`RolloutBackend.rollout_repeats`；`Repairer(full_ladder/export_all_levels/verify_all_levels/continuation_extra/verify_harness_suffix)` + `LevelResult` 新字段 + `lr.n_sampled=len(acts)`（**这会改变 κ 的稀有度项** `log(m/|A|)`，与历史 κ 不可比）；`splice.verify_spliced(harness_suffix, obs_hook)`；`sft_data` 的 `allow_empty` 守卫与 split 查表；`profile.deployable_d1_ratio` + `state_routes`（per-state 内化，正好对症"24 状态只出 3 条可训练修复"）；`arms.py`（warm_only/msh/L0–L4/random/dependence/rarity/level/kappa_shuffled 的共享采样建臂）。
- **仍未覆盖（截至我读到的版本）**：`component_eval.compare_outcomes` 与 `teaching_evolution.accept` **仍用 task 级 bootstrap**；`round_train.py` 仍无 `--arm/--seed/--lr/--view`；`round_diagnose.py` 未传 `full_ladder/harness_suffix/teaching_version`；`pipeline.diagnose` 仍无分层面板、无 per-task try/except、无增量落盘；无多重比较校正；vLLM 采样 seed 仍缺；没有任何脚本调用 `component_accept` 产出 H1。
- **两个必须注意的交互**：
  1. `profile.route()` 默认改成"收益未测就 defer"（`allow_unmeasured_externalize=False`）后，`round_diagnose.py:74` 仍用默认参数调用 → **所有簇都不会再路由到 externalize**，`round_harness_probe` 必然 0 候选。要么显式传 `allow_unmeasured_externalize=True`，要么先测 `ext_gain` 再路由。
  2. `arms.py`/`full_ladder` 的 `export_all_levels` 依赖 `Repairer._export_level`；我在 14:43 读到它尚未定义、且 `verify_spliced` 还不接受 `harness_suffix`（会 `AttributeError`/`TypeError`，在 `repair()` 的 `try/finally` 里直接崩掉整轮）。14:44 再读时两处都已补上——**这类半成品在提交前必须跑一次 CPU 单测**，否则一次 GPU 轮会整轮失败。

---

## 10. 要让全流程一次跑通：最小必要代码改动清单（按依赖顺序）

1. **冻结基线**：先 `git add/commit`（或 stash）当前工作区，跑 `pytest -q`；确认 `Repairer._export_level`、`verify_spliced(harness_suffix=…)`、`arms.py` 三处自洽。
2. **落盘与健壮性（所有后续步骤的前提）**
   - `msh/backends.py:RolloutBackend.rollout`：每题完成即写 `<rollout_dir>/<task_id>.json`，已存在则跳过；`round_diagnose.py` 加 `--rollout-dir`，成功轨迹也保存。
   - `msh/pipeline.py:diagnose`：per-failure `try/except` + 增量 `repairs_partial.json`；`msh/kappa.py:237` 超长改为返回 None → `repair.py` 退化为 `kv=float(level)`。
   - `msh/splice.py:verify_spliced` + `Repairer._context` + `msh/worker.py`：统一接收 `(harness_suffix, obs_hook)`。
3. **面板**：`pipeline.diagnose` 加 `--panel-file/--panel-strategy`，写 `panel_task_ids/n_failures_total/panel_rule`；`catalog.to_profile` 改为合并上一轮 profile 并调 `end_round()`。
4. **H 链**：`round_harness_probe`（传 teacher synthesizer、拆成单候选文件）→ `component_accept`（`--base-harness-json/--repeats/--groups`、`max_regression` 预算、**接受时写 `harness.json` + `component_archive.json`**）→ `harness.hook_spec` 补 `max_fires`/task_features → 组件 id 加 round → `profile.route` 显式决定 `allow_unmeasured_externalize`。
5. **四格与 I_t**：`b2_full_round.slurm` stage C 改成 `--harnesses H0,<H1.json> --repeats k --group-by scenario`（`eval_matrix` 已能出 `two_by_two`）；`pipeline.evaluate/should_stop` 改为四格 + `J(θ,H)`。
6. **G 链**：`TeachingEvaluationBackend` 共享采样/固定 seed；`TeachingEvolution.accept` 加 `min_states`+`insufficient_states`+聚类 bootstrap；`round_teach` 进 B2 slurm；`round_diagnose --teaching-json` 传 `teaching_version`。
7. **数据与臂**：`build_round_data` 加 `history_paths/successes_dir/arm/allow_empty`；`round_train.py` 加 `--arm/--seed/--lr/--view/--history/--successes-dir`；`SubprocessTrainingBackend` 透传 seed/lr 并在 `extra==0` 时拒绝；`sft_data` 加 `--weight-mode {kappa,uniform,shuffled}`；`msh/arms.py` 补 CLI + B2 版 `p2_arms_b2.slurm`；`collect_psp/collect_hz` 加 split 过滤与 replay-clean 门。
8. **统计**：`component_eval`/`teaching_evolution` 切聚类 bootstrap；新增多重比较校正并在汇总处调用；`VLLMStudent` 请求加 `seed`、slurm `vllm serve --seed`；每 cell 记录 `(train_seed, rollout_seed, vllm_seed, repeats)`；协议里用 `power.py` 预注册 MDE 与 k。
9. **可恢复与一致性**：`ArtifactStore` 记录输入/产物 sha256 与 `stage_*.done`；resume slurm 补 `MSH_STUDENT=vllm`、`MSH_VLLM_MAX_TOKENS=512`；统一 `MSH_PROMPT_BUDGET`；给 12-18 的四个修复补回归测试（`Repairer.verify` 写入、`build_round_data` 过滤调用方、`kept==0` 守卫、`max_tasks_per_child`）。