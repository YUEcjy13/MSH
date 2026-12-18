<!-- subagent raw, 2026-12-18T02:48:39.857Z -->

我已完整读完 `scripts/` 下 32 个 Python 脚本、33 个 `.slurm` 文件、`tests/` 下 23 个测试，以及 `msh/` 包的 40 个模块，并对照了 `experiment_protocol.md`、`full_experiment_plan.md`、`experiment_results.md`、`progress.md`。以下是审阅结论。

---

# 一、高危问题清单（P0）

## P0-1 完整闭环的 SFT 路径完全没有 replay-clean 与 split 过滤（数据污染 + 脏数据）

**位置**：`scripts/round_train.py:40,53-54,68` → `msh/backends.py:163-171` → `msh/sft_data.py:80-94 (build_round_data)` → `msh/sft_data.py:39-77 (export_repair_records)`

**问题**：`build_round_data()` 直接把 `repairs` 交给 `export_repair_records()`，**从不调用 `select_clean_repairs()`**。全仓 grep 确认 `select_clean_repairs` 只在 `scripts/build_round1_sft.py:45` 被使用（手工 v3/v4/v5 路径），正式 round 流水线绕过了它。后果有两层：

1. **replay mismatch 记录会进 SFT**。`msh/repair.py` 的 `RepairResult` dataclass 根本没有 `verify` 字段——`verify` 只由 `scripts/repair_demo.py:97` 的 `verify_spliced()` 附加。`round_diagnose.py` 走 `RepairBackend`→`Repairer.repair()`，写出的 `repairs.json` **没有 `verify` 键**。E4/E5/E10 反复证明 replay mismatch 是主要数据质量瓶颈（E10：12 条 repaired 里 3 条 mismatch），而闭环路径一条都拦不住。
2. **split 过滤失效**。`msh/sft_data.py:61` 硬编码 `rec["split"] = "train"`，与 `scripts/export_repairs.py:55`、`collect_psp.py:79`、`collect_hz.py:64` 是同一个坏模式。`round_diagnose.py:29` 的 `--split` 默认 `train`，但 `--task-ids` 可任意传入，脚本内没有任何 split 断言。

**影响**：E6 的 dev_val 污染事故（`experiment_results.md` §E6）在闭环路径上原样重演，且这次连 replay 检查都没有。E11 pilot 恰好只用了 6 个 train 状态才没暴露。

**建议**：`msh/backends.py:169` 改为
```python
from msh.sft_data import select_clean_repairs, load_split_map
clean, stats = select_clean_repairs(repairs, require_replay_clean=True,
                                    split_map=load_split_map(), allowed_splits={"train"})
if len(clean) < len(repairs): ...  # 记录到 summary
summary = build_round_data(self.warmstart_path, clean, ...)
```
并在 `round_diagnose.py` 里给 `RepairBackend` 加一步 `verify_spliced`（或让 `Repairer.repair()` 自己在 `status=="repaired"` 时调用 `verify_spliced` 并写入 `res.to_json()["verify"]`），否则 `select_clean_repairs` 在闭环路径上会把**所有**记录判为 `skipped_replay`（`not v.get("replay_success")` 对缺失键为 True）——加了过滤就必须同时补 verify，两件事必须一起改。

## P0-2 两个 resume/replay 脚本没设 `MSH_STUDENT`，会静默改用 DeepSeek API 当学生

**位置**：`scripts/round_resume_stage_c.slurm:13-16`、`scripts/round_lr5e5_replay.slurm:13-16`

**问题**：这两个脚本只 export 了 `HOME/TMPDIR/HF_HOME/OFFLINE/APPWORLD_*/MSH_PROXY`，**没有 `export MSH_STUDENT=vllm`**（我逐文件统计过：全仓 33 个 slurm 里只有这 2 个跑 rollout 的脚本缺这一行）。`msh/config.py:58` 的默认值是 `"api"`，`msh/students.py:132` 在调用时读环境变量 → `student(model_name=...)` 走 `api_student()`，**`model_name` 参数被完全忽略**，学生变成 `deepseek-v4-flash`（`students.py:32`）。

更糟的是 `msh/backends.py:46` 硬编码 `student_name="vllm"`，所以产出的轨迹 `student` 字段仍写着 `"vllm"`——**日志上完全看不出异常**，只有 TGC 数字会莫名其妙地高（API 学生比 4B 强得多）。`msh/worker.py:26` 用 `student_name=f"{backend}"` 会写 `"api"`，所以 continuation 轨迹会暴露不一致，但没人对比这两个字段。

**影响**：如果用这两个脚本复现 E11 的 stage C（dev_val + teaching + 2×2），得到的 2×2 全部无效。

**建议**：两个文件第 16 行后加
```bash
export MSH_STUDENT=vllm
export MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
```
并在 `msh/students.py:132` 加硬断言：`if backend == "api" and model_name: raise ValueError("api student ignores model_name")`——让这个错误不可能静默发生。

## P0-3 B 线（b2_*）的 `DATA_ROOT` 不跟随 `APPWORLD_ROOT`，reference solution 读错 root、扩展任务全部无法修复

**位置**：`msh/config.py:40`（`DATA_ROOT = RSI_ROOT / "dataset" / "appworld"`，无环境变量覆盖）vs `scripts/b2_*.slurm` 的 `export APPWORLD_ROOT="$BASE/root_msh"`

**问题**：`msh/infopolicy.py:31-32` 的 `_gt_dir()` 用 `DATA_ROOT`，`reference_solution()`（`:44-49`）因此从 **A 线 0.1.3 root** 读 `compiled_solution.py`，而 AppWorld 本身跑在 **B 线 0.2.0 root**。三个后果：

1. B2 train 的 90 个官方 id（`82e2fac_1` 等）在两个 root 都存在 → locator 和 L3/L4 拿到的是 **0.1.3 版本的参考解**，与 0.2.0 环境不匹配 → 修复动作可能是错的，且没有任何校验。
2. B2 train 的 84 个扩展 id 在 A 线 root **不存在** → `reference_solution` 抛 `FileNotFoundError`（split 检查已通过）→ `msh/repair.py:165-168` 捕获后 `status="error"`。**B2 扩展任务的修复率恒为 0**，`b2_full_round.slurm` 的 stage A 会产出 84 个 error。
3. `msh/agent.py:210`、`msh/repair.py:123`、`scripts/export_sft.py:48`、`scripts/collect_psp.py:23` 都用 `DATA_ROOT` 做 `shutil.rmtree` 清理 → **B 线的 `msh_scratch/*` 实验目录永远不会被清理**，在 `$BASE/root_msh/experiments/outputs/` 里持续堆积（174 任务 × 大量 continuation）。

**建议**：`msh/config.py:40` 改为
```python
DATA_ROOT = Path(os.environ.get("APPWORLD_ROOT", str(RSI_ROOT / "dataset" / "appworld")))
```
并在 `b2_*.slurm` 里显式 `export APPWORLD_ROOT=...`（已有）。同时在 `b2_full_round.slurm` stage A 前加一个 preflight：对 `TRAIN_IDS` 逐个 `reference_solution()`，缺一个就 exit 1。

## P0-4 `b2_full_round.slurm` 申请 gpuB，但 stage A 需要教师 API——必然失败

**位置**：`scripts/b2_full_round.slurm:3`（`-p gpuB`）+ `:72-74`（`round_diagnose`）+ `:21`（`MSH_PROXY=""`）

**问题**：`experiment_results.md` 附注明确写「gpuB 教师网络：DNS 解析失败、Ark IP 443 不可达；教师修复必须走 A6000/L20」，E10 也写「gpuB 无教师网络」。`round_diagnose` 的 locator/help 全靠 `ChatModel`（`msh/llm.py:85-90`，`MSH_PROXY=""` → `EXTERNAL_PROXY=None` → 直连）。在 gpuB 上每个 failure 都会在 `locator:` 处失败（`repair.py:166-168`），stage A 产出全 `error`，然后 stage B 用空修复集训练，stage C 的 2×2 只是在比「多训了 1 epoch 的 warm-start」。

**建议**：`-p gpu-A6000`（或把 stage A 拆成独立 A6000 作业 + `--dependency=afterok`）。同时把 `:22` 的 `MSH_MAX_REPAIR_FAILURES=24` 保留但见 P0-6。

## P0-5 B 线两个脚本的默认 `THETA0` 指向不同且无文档的产物，其中一个是 1 步诊断 adapter

**位置**：`scripts/b2_full_round.slurm:27`（`THETA0=${THETA0:-$MSH/project/msh/runs/b2/warmstart_adapter}`）vs `scripts/b2_round_smoke.slurm:26`（`THETA0=${THETA0:-$MSH/project/msh/runs/full/diag_sft_warm}`）

**问题**：`runs/full/diag_sft_warm` 是 `scripts/sft_diag.slurm:19-21` 用 `--limit 4 --max-steps 1 --grad-accum 1` 训出来的**一步诊断 adapter**（4 条 warm-start 记录、1 个优化步）。`b2_round_smoke.slurm` 把它当作 B2 的学生 θ0。任何用默认参数提交的 B2 smoke 都在测一个几乎没有训练的模型。同时 `b2_round_smoke.slurm:29` 的 `WARMSTART=.../empty_warmstart.jsonl` 也不在仓库里（`data/` 未提交），缺文件时 `read_jsonl` 直接 `FileNotFoundError`。

**建议**：`b2_round_smoke.slurm:26` 改为 `${THETA0:?set THETA0}`（强制显式传），`:29` 同理；`b2_full_round.slurm:27` 保留但加 `[ -d "$THETA0" ] || { echo "missing adapter"; exit 1; }`。

## P0-6 `evaluate.py --compare` 的配对 bootstrap 把「没跑的任务」当失败，跨 arm 样本量不等时静默给出错误 CI

**位置**：`scripts/evaluate.py:128-146`（对比路径）vs `:83-105`（单 arm 路径）

**问题**：单 arm 的 `_bootstrap`（`:87-90`）会按 `loaded_task_ids` 过滤，只重采样真正跑过的任务。但对比路径 `:133` 直接 `scen = list(m_a["scenario_tasks"].items())`——**用整个 split**，然后 `:138` 读 `m_b["task_success"][t]`，而 `_metrics:41` 对缺失记录返回 `False`。所以 A 跑满 30 题、B 只跑 3 题时，`delta_tgc_ci95` 仍然会算出来，并且把 B 的 27 个缺失全当失败。E10 的 1972337（只跑 3/30）就是靠人工发现的（`experiment_results.md` §E10「不能作为 dev_sel 正式结果」），脚本本身没有任何保护。

**建议**：`scripts/evaluate.py:133` 改为
```python
loaded_both = set(m_a["loaded_task_ids"]) & set(m_b["loaded_task_ids"])
scen = [(s, [t for t in ts if t in loaded_both]) for s, ts in m_a["scenario_tasks"].items()]
scen = [(s, ts) for s, ts in scen if ts]
if not scen: raise SystemExit("no paired tasks")
result["n_paired"] = sum(len(ts) for _, ts in scen)
```
并在输出里同时打印 `n_paired`；`delta_tgc` 也改成基于 `loaded_both` 的差值，而不是 `m_a["tgc"] - m_b["tgc"]`（后者分母是整个 split）。

## P0-7 失败面板的选取顺序不确定（`as_completed`），配合 `MSH_MAX_REPAIR_FAILURES` 截断后不可复现

**位置**：`msh/backends.py:67-71`（`for f in as_completed(futs): out.append(...)`）→ `msh/pipeline.py:69-77`（`failures = [t for t in trajs if not t.success]`；`failures = failures[:max_failures]`）

**问题**：`trajs` 的顺序是**完成顺序**，随 worker 调度和 vLLM 负载变化。`b2_full_round.slurm:22` 设了 `MSH_MAX_REPAIR_FAILURES=24`，于是「取前 24 个失败」每次跑都不一样。cluster 构成、routing、最终 SFT 数据集都随之变化。E3/E10 手工用 `selected.json` 固定面板（`runs/full/p1/selected.json`），正式闭环没有等价机制。

**建议**：`msh/backends.py:70` 后加 `out.sort(key=lambda t: t.task_id)`；`msh/pipeline.py:77` 改成按 `sorted(failures, key=lambda t: t.task_id)[:max_failures]`，并把选中的 task_id 列表写进 `diagnosis.json`（`round_diagnose.py:79-83` 已有 `tasks` 字段，但记的是输入任务而非被选中的失败）。

## P0-8 缺少「仅 warm-start 续训」的对照臂——所有 MSH 增益都混淆了「多训 1 epoch」

**位置**：整个 `scripts/` 目录

**问题**：`round1_v5_sft.slurm` / `round1_v5_lr5e5_sft.slurm` 训的是 `221 warm-start + 22×3 repair`，从 canonical adapter 续训 1 epoch。lr5e5 相对 θ0 的 +7.8 pp（`experiment_results.md:414`）**完全可能只来自「在 221 条 warm-start 上再过一遍」**（rehearsal / 抗遗忘），与修复数据无关。仓库里唯一接近这个对照的是 `scripts/sft_diag.slurm:19-21`，但它是 `--limit 4 --max-steps 1`，根本不是对照实验。`experiment_results.md` §E10 自己把「更新强度/遗忘是 v5 的主要问题」列为解释，但从未做过区分两者的实验。

**建议**：新增 `scripts/round1_warmonly_sft.slurm`，参数与 `round1_v5_lr5e5_sft.slurm:23-27` 完全一致，只把 `--data` 换成 `data/sft/warmstart_train_combined3_plan.jsonl`（221 条，无 repair），`--out runs/full/round1_warmonly_lr5e5_sft/adapter`。然后用同一 3 seed × 30 dev_sel 评测，做 `warmonly − θ0` 与 `lr5e5 − warmonly` 两个配对 bootstrap。**在拿到这个数字之前，「MSH 内化有效」这个 claim 不成立**。这是当前最高优先级的实验缺口。

## P0-9 2×2 交互项从未被任何脚本计算；`eval_matrix` 只跑 H0，2×2 退化成 1×2

**位置**：`scripts/eval_matrix.py:41-54`（只调 `_metrics`，无 bootstrap、无交互项）、`scripts/round_cycle.slurm:94-97`、`scripts/round_cycle_pilot.slurm:107-110`、`scripts/b2_full_round.slurm:84-85`、`scripts/round_resume_stage_c.slurm:48-50`、`scripts/round_lr5e5_replay.slurm:54-56`——全部 `--harnesses H0`

**问题**：`msh/evaluation.py:20-55` 实现了 `interaction_term` / `TwoByTwo` / `paired_delta`，`tests/test_evaluation.py` 也测了，但**没有任何脚本调用它们**（全仓 grep 确认）。同时所有 2×2 作业的 `--harnesses` 硬编码 `H0`，`HARNESS_JSON` 为空时 `HARNESSES="H0"`，所以四个 cell 里 `J(θ_t,H_t) == J(θ_t,H_0)`、`J(θ_0,H_t) == J(θ_0,H_0)`，**交互项恒等于 0**。`experiment_results.md` §E11 报的「theta0/H0 = 5/10，theta1/H0 = 6/10」确实只有 2 个 cell。协议 §2/§F4 声称的「2×2 交互项」在实现上不存在。

**建议**：`scripts/eval_matrix.py` 末尾加
```python
from msh.evaluation import TwoByTwo, paired_delta
if {"theta1|H0","theta1|H_t","theta0|H0","theta0|H_t"} <= set(matrix):
    t = TwoByTwo(...); result["two_by_two"] = t.to_dict()
```
并对每个 cell 的 `task_success` 做 `paired_delta`（`_metrics` 已返回 `task_success`，只是被 `eval_matrix.py:50` 存进 `cell["metrics"]` 了，可以直接用）。slurm 侧把 `--harnesses` 改成 `H0,${HARNESS_JSON:-$OUT_ROOT/$RUN_ID/$RD/harness.json}`，让 `round_harness_probe`/`pipeline.update_harness` 写出的 `harness.json` 真的进 2×2。

## P0-10 `round_cycle.slurm` 的默认预算与时限不匹配，且 diagnose 全程不落盘

**位置**：`scripts/round_cycle.slurm:8`（`--time=03:00:00`）、`:79-80`（未传 `--m/--n` → `round_diagnose.py:37-38` 默认 `m=4, n_cont=4`）、`scripts/round_diagnose.py:75-83`（所有产物在最后一次性写）

**问题**：`experiment_results.md` §E4 记录「24 状态、m=n=2」跑了 **5 小时 35 分**。`round_cycle.slurm` 用 m=n=4（成本约 4×）、在完整 train split 上跑、还带 SFT + dev_val + teaching + 2×2，却只给 3 小时。必然超时。更严重的是 `round_diagnose` 的 catalog/profile/routing/repairs 全部在 `:75-83` 一次性写盘，**跑 2 小时后被 kill 则全部丢失**；`round_devval.py:54` 同理（devval.json 在所有 rollout 跑完后才写）；`eval_matrix.py:52` 按 cell 写但不按 task 写，cell 内被 kill 则整 cell 丢失。

**建议**：(a) `round_cycle.slurm:79-80` 显式加 `--m "${DIAG_M:-2}" --n "${DIAG_N:-2}"`（与 pilot 版一致），`--time` 提到 `08:00:00`；(b) `round_diagnose.py` 在 `:78` 之后立刻 `store.write_round_json(..., "repairs_partial.json", repairs)`，每完成一个 failure 覆写一次；(c) `round_devval.py` 每条 rollout 完就 `t.save(...)`（`:46` 已经是循环内保存，OK），但把 `devval.json` 的写入移到循环内增量更新。

## P0-11 `RolloutBackend` 缺 `max_tasks_per_child=1`，AppWorld 全局状态在同进程内跨任务泄漏

**位置**：`msh/backends.py:67`（`ProcessPoolExecutor(max_workers=self.workers)`）vs `scripts/rollout.py:113`（`ProcessPoolExecutor(a.workers, max_tasks_per_child=1)`）

**问题**：`rollout.py` 的模块 docstring（`:4-6`）明确写「Each task runs in its own process (AppWorld uses a global IPython shell and freezegun, so threads are not safe)」，并因此设了 `max_tasks_per_child=1`。`RolloutBackend` 是 `round_devval` / `eval_matrix` / `MSHPipeline.diagnose` 的唯一 rollout 实现，却**没有**这个参数——worker 进程会顺序处理多个任务，共享同一个 AppWorld IPython shell 与 freezegun 状态。`f0_rollout.slurm` / `g1_eval.slurm` 用 `rollout.py`（安全），2×2 用 `RolloutBackend`（不安全），**同一模型同一 split 的两条路径不可比**。

**建议**：`msh/backends.py:67` 改为 `ProcessPoolExecutor(max_workers=self.workers, max_tasks_per_child=1)`。这会让 worker 启动开销上升（每个任务重新 import appworld），但和 `rollout.py` 一致，可以先在 10 个任务上测一次 TGC 是否变化来确认影响。

## P0-12 `round_train.py` 绕过 `MSHPipeline.update_model`，dev_sel 接受门在正式脚本里从未生效

**位置**：`scripts/round_train.py:68`（`update = tb(reps, routing, a.init_adapter)`）vs `msh/pipeline.py:137-148`（接受门）

**问题**：`pipeline.update_model` 里有一段明确的接受门：`if update.accepted and self.b.accept_model is not None: ... if not (gain > cfg.min_accept_gain and lower > 0.0): return ModelUpdate(accepted=False, ...)`，注释写「Without this hook a successful training subprocess is not evidence that theta improved; the candidate is rolled back」。但 `round_train.py` **直接调用 `SubprocessTrainingBackend`**，完全不经过 `MSHPipeline`，`accept_model` 从未被构造。`tests/test_bugfixes_20261217.py:73-87` 测的是 pipeline 层的门，脚本层没有对应实现。实际流程是：训练 → 手工提交 `eval_matrix` → 人工看数字决定是否回滚，没有自动回滚、没有 `model_update.json` 里的 `accepted=false` 记录。`round_cycle.slurm` 甚至在 stage B 之后无条件把 `THETA1` 交给 stage C 的 `--lora-modules theta1=$THETA1`。

**建议**：`scripts/round_train.py` 增加 `--accept-task-ids`/`--accept-seed`，在 `tb(...)` 返回 `accepted=True` 后调一次 `RolloutBackend.outcomes` 做 θ0/θ1 配对（用 `msh.component_eval.compare_outcomes`，它已经返回 `gain` + `paired_bootstrap_ci`），把结果写进 `model_update.json` 并在 `accepted=False` 时**不覆盖** `state.theta_path`。或者更简单：至少在 `round_cycle.slurm` stage B 之后加一个显式 gate 脚本，把 `theta1` 的接受决定写进 manifest，再让 stage C 读它。

---

# 二、实验设计改进建议（P1）

## P1-1 「全阶梯 + κ̂ 选择」实际只比较 1–2 个档位，选择信号消融因此无意义

**位置**：`msh/repair.py:207-212`（`if first_ok == 0 and level > 0: break`；`if first_ok is not None and level > first_ok + self.extra_levels: break`）+ `msh/backends.py:90`（`max_levels_after_first: int = 1`）+ `msh/repair.py:61` 默认 1

**问题**：MSH 分支 `levels = list(range(5))`，但 `first_ok == 0` 时立刻 break，`first_ok` 非 None 后只再试 1 个档位。所以候选集最多是 `{first_ok, first_ok+1}`；L0 成功时只有 1 个候选。E3/E4 的档位分布（L0=9/10、L4=7/3）与此一致。而 `--selection dependence/rarity/level` 消融（协议 §2）在候选集为 1 时与 MSH 完全相同，在候选集为 2 时只是二选一的平局打破。**这个消融臂在当前实现下无法支撑任何结论**。

**建议**：给 `repair_demo.py` / `RepairBackend` 加 `--max-levels-after-first`（正式实验设 `4`，即真全阶梯），并单独跑一组 `max_levels_after_first=1` vs `4` 的对照，把「早停」本身作为一个被报告的实现选择。另外在 `compare_repairs.py` 的输出里加一列「每状态的候选档位数」，让读者能看到消融臂是否真的有区分度。

## P1-2 P2 核心 baseline 对比只有 smoke 配置，且 `compare_repairs.py` 没有任何统计检验

**位置**：`scripts/p2_arms.slurm:8`（`--time=01:30:00`）、`:34-36`（`N=5, M=1, NQ=1`）、`:33`（`SRC=runs/g1_rollout_train_sft_10scen`）；`scripts/compare_repairs.py:28-60`

**问题**：
- 唯一的 P2 臂对比脚本硬编码在协议 §3 的「第一轮 smoke：m=n=1，失败集 5 个」配置。协议 §3 要求「第二轮：m=n=2，失败集 10 个；正式比较」，`experiment_results.md` 里 E1–E11 **完全没有 P2 结果**——论文的核心 claim（MSH 优于固定档位/random/AHEAD/CausalFlow）从未被正式测过。
- `compare_repairs.summarize` 只算边际均值：`repair_rate = repaired/n`，`n` 是**该 arm 目录下实际存在的文件数**。arm 被 kill 时 n 不等，rate 仍会算出来并排进表里，没有任何「同一失败集」校验、没有配对检验、没有 CI。协议 §3 要求「按任务/场景配对 bootstrap；每个 arm 至少 3 个 seed」。
- `--time=01:30:00` 跑 7 个 arm × 5 状态（每 arm 含 vLLM 已启动的共享开销）大概率超时；`repair_demo.py:64-70` **没有 resume**（不像 `rollout.py:111` 会跳过已有文件），超时后重跑全部从头来。

**建议**：(a) `compare_repairs.py` 加 `--require-same-panel`（各 arm 的 `task_id` 集合必须相同，否则 exit 1）、`--boot 2000`，对 `repaired` 做**按 task 配对**的 bootstrap（用 `msh.search.paired_bootstrap_ci`），输出 `Δrate` 与 CI；(b) 新建 `p2_arms_full.slurm`：`N=20, M=2, NQ=2`、`--time=12:00:00`、`REPAIR_SEED` 跑 3 个（`20261214/15/16`）并把 seed 写进 `TAG`；(c) `repair_demo.py` 加 skip-existing。

## P1-3 κ 加权在 `T_w=1.0` 下几乎是 no-op，「κ 加权 SFT」这个 arm 名不副实

**位置**：`msh/splice.py:44`（`repair_weight = exp(-kappa/T_w)`）、`scripts/export_repairs.py:28` 的注释（「P1 per-token kappa is 0-1.24, so 1.0 keeps L4 repairs alive」）、`scripts/train_sft.py:56-77`

**问题**：E3/E4 的 κ_per_token ∈ [0, 1.24]，T_w=1 → w ∈ [0.29, 1.0]，而 L0 修复（占 7–10/13）κ≈0.014 → w≈0.986。v5 的 22 条修复里绝大多数权重在 0.95–1.0。`experiment_results.md` §E10 报的 v5 vs v3 差异（−7.8 pp）与「κ 加权」关系极小——真正的差异来自数据量（13→22）和 Trainer scaling 修正。E7 的口径修正说 v3/v4 的权重被归一化约掉，v5 修正了归一化，但**修正后的权重幅度本身太小**。

**建议**：做 `T_w ∈ {0.1, 0.3, 1.0}` 的扫描（`T_w=0.1` 时 w ∈ [4e-6, 0.87]，L4 会被显著压制），或者加一个 **κ-shuffled 对照**（把 κ 在 22 条记录间随机置换，权重分布相同但与档位无关）——这才是能证明「κ 信号有用」的最小实验。当前 `round1_v5_sft.slurm` 的 `--tw 1.0` 无法支撑 κ 加权的任何结论。

## P1-4 `MSH_VLLM_MAX_TOKENS` 在 512 与 3000 之间不一致，跨脚本 TGC 不可比

**位置**：`scripts/g1_eval.slurm:31`（512）、`p1*.slurm`/`p2_arms.slurm`/`g2_repair.slurm`（512）、`f0_rollout.slurm:25`（3000）；**缺失**（→ `msh/students.py:60` 默认 3000）：`eval_matrix.slurm`、`round_cycle.slurm`、`round_cycle_pilot.slurm`、`b2_*.slurm`、`round_resume_stage_c.slurm`、`round_lr5e5_replay.slurm`、`smoke_full_chain.slurm`、`g1_rollout.slurm`

**问题**：协议 §6 明确写「评测上下文：`max_model_len=40960`，`MSH_VLLM_MAX_TOKENS=512`」。dev_sel 的 θ0 基线（g1_eval，512）与 2×2 的 cell（eval_matrix，3000）用不同生成预算。停止序列是 `["\nOutput:", "```\n"]`（`students.py:50`），所以多数生成会早停，但长 thought 的动作会被 512 截断 → 动作分布不同。**θ0 的 0.433/0.567/0.567 与 2×2 里的 θ0 cell 不可直接比较**。

**建议**：在 `msh/config.py` 加 `VLLM_MAX_TOKENS = int(os.environ.get("MSH_VLLM_MAX_TOKENS", "512"))` 并让 `students.py:69` 用它（把默认从 3000 改成 512，与协议一致），然后所有 slurm 统一显式 export。`f0_rollout.slurm:25` 的 3000 是有意为之（失败集采集），要在文档里写明「失败集用 3000、评测用 512」并说明后果。

## P1-5 H 外化在当前接受规则下几乎不可能被接受（`max_regression=0` + 单 seed）

**位置**：`msh/externalize.py:316-332`（`max_regression: int = 0` → 任何 1 个任务退化就拒绝）、`msh/round.py:35`（`min_accept_gain=0.0`）、`scripts/component_accept.py:28`（单 seed）

**问题**：dev_sel 30 题、θ0 自身跨 seed 波动 13→17/30（`experiment_results.md` §E7）。一个真正有效的组件在 30 题上「改善 3 题、退化 1 题」的概率不低，而 `len(comparison.regressions) > 0` 直接拒绝。同时 `component_accept.py` 只跑 1 个 seed（默认 100）。E11 的「externalize candidates=0」和 E10 的「不能为了三方都有更新而降低 n_min 或硬造组件」都印证了 H 侧永远 no-op。

更根本的是 `msh/profile.py:79-87` 的 `deployable_d1`：`all(level == 2 for level in levels)`——要求簇内**所有**修复都是 L2。L2 只占 E3/E4 的 1–5 条，簇内只要混一个 L0 或 L4 就整簇不可部署。这把「簇的最佳修复用了 L2」和「簇可部署」混为一谈。

**建议**：(a) `deployable_d1` 改为 `levels and sum(l == 2 for l in levels) / len(levels) >= 0.5 and 4 not in levels`（多数 L2 且无 L4），并在 `tests/test_full_framework_core.py::test_d1_deployability` 里更新断言；(b) `component_accept.py` 支持 `--seeds 100,101,102`，先按 seed 取平均再配对 bootstrap，`max_regression` 改成 `max(1, int(0.05*n))`；(c) 在论文里明确写「第一版 D1 下 H 侧在 A 线是 no-op」并把它作为一个 negative result，而不是让「三方协同进化」只靠模型一侧支撑。

## P1-6 Teaching G 的接受检验在 ≤10 个 dev_val 失败状态上做 bootstrap，统计上不可能通过

**位置**：`msh/teaching_evolution.py:116-119`（`paired_bootstrap_ci(new.per_state_scores, old.per_state_scores)`，`ci[0] <= min_gain` 就拒绝）+ `scripts/round_teach.py:32`（`--kappa-max 0.5`）

**问题**：E11 的 S_val 是 5 个 dev_val 失败状态。5 个配对分数的 percentile bootstrap 要得到严格正的 95% 下界，需要 5 个状态全部改善（且幅度一致）。E11 报「3 proposals 全部拒绝（CI 下界不正）」——这是规则的必然结果，不是 proposal 不好。

**建议**：把 S_val 扩到 B2 的 63 个 dev_val 任务（`b2_full_dev_val.txt`），或者把接受规则改成「点估计改善 + 单侧符号检验 p<0.25」这类适合小样本的规则，并在 `TeachingEvolution.accept` 里显式检查 `old.n_states >= 20` 否则返回 `"insufficient_states"` 而不是伪装成「CI 不正」。当前实现会把「样本量不足」误报成「方法无效」。

## P1-7 κ gate 在 diagnosis 与 teaching 之间不一致

**位置**：`msh/backends.py:82-107`（`RepairBackend` 不传 `kappa_max` → `Repairer.kappa_max=None`）vs `scripts/round_teach.py:62-65`（`Repairer(..., kappa_max=a.kappa_max)`，默认 0.5）

**问题**：diagnosis 阶段不过滤任何 κ（全部记录进 `repairs.json` 和 routing），teaching 阶段把 κ>0.5 的修复判为 `unrealizable`。于是 `coverage`/`kappa_bar` 在两个阶段口径不同，`profile.route(kappa_max=0.5)` 用的 `kappa_bar` 来自未过滤的集合，而 teaching 的 `coverage` 来自过滤后的集合。E11 报「old/new coverage 0.6/0.6，kappa 0/0」——kappa=0 可能就是这个不一致导致的（`teaching_eval.py:35-40` 只对 `status=="repaired"` 算 κ，而 `unrealizable` 的不算）。

**建议**：`scripts/round_diagnose.py:69` 显式传 `kappa_max`（与 `RoundConfig.kappa_max` 同源，加 `--kappa-max` CLI 参数，默认 0.5），并让 `round_teach.py` 复用 `round_diagnose` 写进 `diagnosis.json` 的 `kappa_max`，而不是各自默认。

## P1-8 `probe_repair_nll.py` 用硬编码 `rows[221:]` 切片，且只测训练集

**位置**：`scripts/probe_repair_nll.py:29`（`for r in rows[221:]`）

**问题**：221 是 warm-start 记录数，硬编码。若基底数据换成别的规模（或 `build_round1_sft` 的 `--repeat` 改变导致顺序变化），切片会静默取错记录——可能把 warm-start 记录当修复记录测，或者漏掉修复记录。没有任何断言。同时这个 probe 测的 13 个状态**全部在 v3/v4/v5 的训练集里**（`experiment_results.md` §E9/§E10），所以它只能测「记住了多少」，不能测泛化。E10 的结论「v5 并不是没学会决定性动作」因此是循环论证的一部分。

**建议**：(a) `:29` 改为 `for r in rows: if r.get("meta",{}).get("repair_only"): ...`，或读 `*.summary.json` 里的 `base` 计数；(b) 增加 `--held-out` 模式：从 P1b 的 17 个状态里留出 4 个不进 SFT，专门测这 4 个的 a* NLL——这样 probe 才能区分「局部拟合」和「局部泛化」，直接回应 E10 的「局部动作学习没有转化为完整任务收益」。

## P1-9 `split="train"` 硬编码在四处，B 线 `transfer_eval` 在 `load_split_map` 里被静默丢弃

**位置**：`msh/sft_data.py:61`、`scripts/export_repairs.py:55`、`scripts/collect_psp.py:79`、`scripts/collect_hz.py:64`；`msh/sft_data.py:102`（`for split in ("train","dev_val","dev_sel","test_normal","test_challenge")`）

**问题**：前四处把任何来源的记录都标成 `train`（E6 事故的机制）。`load_split_map` 的 tuple 漏了 `transfer_eval`（`splits_manifest_b2.json` 里有 6 条），所以 `--splits transfer_eval` 会让 `split_map.get(tid)` 返回 `None` → `select_clean_repairs` 把它们全算进 `skipped_split` 并静默返回空集。将来若有人「顺手」把 `transfer_eval` 加进 tuple，这 6 条立刻变成可训练。

**建议**：四处改成 `rec["split"] = split_map.get(tr.task_id, "unknown")`，并在 `split == "unknown"` 时跳过 + 计数；`msh/sft_data.py:102` 改成遍历 manifest 的所有 split 键，并加一条测试：manifest 里出现的每个 split 都必须出现在 `load_split_map()` 的输出里。

## P1-10 跨线 dev_sel 重叠：A 线已用 30 题做了 ≥6 轮模型选择，B 线的 dev_sel 84 题包含这 30 题

**位置**：`manifests/splits_manifest_b2.json`（`dev_sel` 84 = A 线 30 + 扩展 54）、`scripts/b2_full_round.slurm:84-85`

**问题**：我核对了两个 manifest 的交叉重叠：A⊂B（train 90/27/30 全部被 B2 包含），B2 内部各 split 互不相交，**B2 train/dev_val/dev_sel 与 test_normal(168)/test_challenge(417) 零重叠**——test 集本身是干净的。但 B2 的验收面板 84 题里有 30 题已经在 E7/E8/E10 中被 v3/v4/v5/lr5e5/θ0 反复比较过（`experiment_results.md` 的所有 dev_sel 数字）。B2 若用这 84 题做接受检验，有效独立题数是 54，且那 30 题已经 selection-saturated。`progress.md:575` 写「`eval` 是扩展池内部留出，不是最终测试集」——这点文档是对的，但没提 dev_sel 的跨线重叠。

**建议**：在 `splits_manifest_b2.json` 里把 A 线那 30 个 dev_sel id 单独标一个 `dev_sel_burned`（或写进 `note`），`b2_full_round.slurm` 的 `DEV_SEL_IDS` 改用 `b2_ext_dev_sel.txt`（只含 54 个扩展题），并把 30 个已用题的报告单独列出。同时 `transfer_eval` 只有 1 个族 6 条（SGC 只能是 0/1），要么扩到 3 族 18 条，要么明确写「transfer 只报 TGC」。

## P1-11 成本四轴缺两项：学生生成 token 与 scorer 前向从未被记录

**位置**：`scripts/repair_demo.py:85`（`lambda: student(temperature=1.0)[0]`——每次调用新建 `VLLMStudent`，返回的 `meter` 被丢弃）、`msh/counterfactual.py:63-67`（continuation 在子进程里跑，`worker.py:29` 把 usage 写进 `tr.meta["student_usage"]` 但 `estimate_q` 只返回 `Trajectory`，`repair.py` 从不读这个字段）

**问题**：协议 §3 要求「成本四轴：环境步数/生成 token、教师 prompt/completion token、scorer 前向、训练 GPU 秒」。教师成本有 `UsageMeter`（`repair.py:87-111` 还做了 per-repair delta），训练成本有 `train_gpu_seconds`。但**学生生成 token 完全没记录**（P1/P2 全部修复臂），**scorer 前向次数也没记录**（`VLLMScorer` 无计数器）。所以「MSH 比固定档位更省」这个 claim 目前无法量化。

**建议**：`msh/kappa.py` 的 `VLLMScorer` 加 `self.n_calls` / `self.n_prompt_tokens`；`msh/repair.py` 用一个共享的 `student()` 工厂（缓存 client、复用 meter），在 `res.cost` 里加 `"student": cm.meter.as_dict()` 和 `"scorer_forwards": scorer.n_calls`；`msh/counterfactual.py:96` 的 `QEstimate` 加一个 `student_tokens` 字段从 `conts[i].meta["student_usage"]` 汇总。`compare_repairs.py` 加两列。

## P1-12 `Repairer.workers` 是死参数；`--workers` 对修复阶段完全无效

**位置**：`msh/repair.py:62,76`（`self.workers = workers`，全文件再无引用）、`msh/counterfactual.py:92`（`ThreadPoolExecutor(min(workers, n))`，`workers` 默认 4 且 `repair.py:181,235` 从不传）

**问题**：`round_diagnose.py:35` 的 `--workers`、`round_teach.py:38` 的 `--workers`、`RepairBackend.workers`（`backends.py:91`）全部只影响 rollout 并发，**对 continuation 并发无任何作用**（恒为 4）。E11 记录的「降低 `m=n=1`、workers=1，并把 `ChatModel` 重试改为 10 次」这条工程修复里，`workers=1` 是无效操作。

顺带：`msh/llm.py:77` 的 `max_retries` 默认是 **8**，而 `experiment_results.md` §E11 写「改为 10 次」——文档与代码不符（只能靠 `TEACHER_MAX_RETRIES` 环境变量覆盖，slurm 里没设）。

**建议**：`msh/repair.py:181,235` 传 `workers=self.workers` 给 `estimate_q`；`msh/llm.py:77` 默认改 10 并在 `round_cycle*.slurm` 显式 `export TEACHER_MAX_RETRIES=10 TEACHER_BACKOFF=5`；同步修正 `experiment_results.md` §E11 的描述。

## P1-13 一个长上下文状态会杀掉整轮多小时的作业（scorer 抛异常无兜底）

**位置**：`msh/kappa.py:237-241`（`raise ValueError("context length ... exceeds MSH_VLLM_MAX_MODEL_LEN")`）→ `msh/repair.py:247,252`（`_kappa` / `max(ok, key=scorer.logprob)` 无 try）→ `msh/repair.py:164-291`（`try/finally`，**无 except**）→ `msh/pipeline.py:81`（`r = self.b.repair(t)` 无 try）→ `scripts/repair_demo.py:94`（无 try）

**问题**：`VLLMScorer.logprob` 明确拒绝截断（注释「do not truncate for kappa」）。prompt budget 是 32768（`agent.py:94`）+ 动作 token，正常不会超 40960；但 `with_help(msgs, help_text)`（`repair.py:138`）会再加一段 help 文本，且 `_context` 用 `fit_history` 的估算 token 数（`context.py:55-81`，`chars_per_token=1.5` 是上界估计，安全）。一旦真的超了（或 vLLM 返回 5xx，`kappa.py:227` 的 `raise_for_status` 也会抛），**整个 diagnosis 崩溃，之前所有 rollout 和已完成的 repair 全部丢失**（`round_diagnose.py:75-83` 还没写盘）。`repair_demo.py` 同理。

**建议**：`msh/repair.py` 在 `:247` 和 `:252` 外包 `try/except Exception as e: self._log(...); ke=None`，让 κ 缺失时退化为 `kv=float(level)`（`:255` 已有这个 fallback）；`msh/pipeline.py:81` 和 `scripts/repair_demo.py:94` 外层加 `try/except`，失败时写入 `{"task_id":..., "status":"error", "error":repr(e)[:300]}` 并继续。

## P1-14 PSP-SFT / Harness-Zero 基线既不匹配失败集也不匹配教师预算

**位置**：`scripts/collect_psp.py:52-61`、`scripts/collect_hz.py:39-48`（`fails = fails[:a.n]`，`n` 默认 5，glob 字母序）

**问题**：两个基线都取 `--src` 目录下**字母序前 n 个失败**，既不是场景分层（E3/E10 用的是「每场景最多 1 个」），也不是 MSH 用的 `selected.json` 面板。协议 §2 要求「同一失败集、同一 seed、同一 m,n,β、同一教师预算口径」。教师预算上：PSP 是 1 次 hint + 1 次 audit，HZ 是每步 1 次 reviewer（`msh/reviewer.py:70`，`max_tokens=6000`），MSH 是 locator（48k tokens）+ 若干 help（12k tokens）——完全不可比，也没有任何脚本做预算对齐。

**建议**：`collect_psp.py` / `collect_hz.py` 加 `--task-ids`（与 `repair_demo.py:41` 的 `--only` 对齐），正式实验统一传 `runs/full/p1/selected.json` 里的 24 个 id；两个脚本的 summary 里已经有 `teacher.meter.as_dict()`，在 `compare_repairs.py` 里加一个 `--arm psp=...` 分支把教师 token 一起列进表里，让「同等教师预算」这个 claim 至少可被读者核对。

---

# 三、次要问题（P2）

**脚本 bug / 静默错误**

1. `scripts/round_train.py:40,41` — `store.read_json(...)` 缺文件返回 `None`，`:53` 的 `[r for r in repairs ...]` 会 `TypeError: 'NoneType' is not iterable`。改成 `... or []` 并在空集时 exit 1。
2. `scripts/rollout.py:111` + `scripts/evaluate.py:26-29` — resume 只看文件存在；被 kill 时写了一半的 JSON 会被 `_load` 的 `except: continue` 静默跳过 → 该任务在 `tgc` 里算失败、在 `n_loaded` 里消失。建议 `Trajectory.save` 写临时文件再 `os.replace`（`msh/artifacts.py:114-116` 已经是这个模式），并在 `rollout.py:111` 用 `try: json.load` 校验。
3. `scripts/train_sft.py:171-173` — `if not any(x != -100 for x in labels): labels[-1] = ids[-1]`。当模板对齐失败（`:146-148` 的 `continue`）时，会把**序列最后一个 token**（通常是 observation 文本）当监督目标。这是静默的错误监督。建议改成 `raise` 或至少 `print` + 计数到 summary。
4. `scripts/train_sft.py:49-53` — `ids[:head] + ids[-tail:]` 拼接后 attention_mask 全 1，模型看到的是一个中间被挖掉的序列，RoPE 位置连续但语义断裂。E1 的注释说这是有意的（保 `complete_task`），但值得在文档里写明这是近似；更好的做法是保留 head 全部 + tail，并在拼接处插一个显式的 `[Context note]`（`msh/context.py:21` 已有这个常量）。
5. `msh/splice.py:30` — `help_in_history` 被算出来但**全仓无任何地方使用**（grep 确认）。`select_clean_repairs` 只看 `replay_success`/`replay_mismatch`。在 `sft_data.py:123-127` 里加一条 `if v.get("help_in_history"): skipped_help += 1; continue`。
6. `msh/repair.py:287` — `res.status = "repaired" if spliced.success else ("partial" if force else "repaired")`。`force=False` 且 `spliced.success=False` 时标 `"repaired"`。当前不可达（`first_success` 只返回成功的），但是死代码且语义危险。改成显式 `if spliced.success: "repaired" elif force: "partial" else: "unrealizable"`。
7. `msh/worker.py:25` — `ReactCodeAgent(max_steps=job["max_steps"])` 不传 `harness_suffix` / `obs_hook`。而 `msh/repair.py:82` 的 `self.agent` 带了 `harness_suffix`。**当 H≠H0 时，Q̂ 在 H0 下测、部署在 H_t 下跑**，`Repairer(harness_suffix=...)` 是个半生效的参数。当前 H 恒为 H0 所以是潜在问题；一旦 P1-5 修好、H 真的外化了，这会立刻变成 bug。`job` dict 里加 `harness_suffix` / `hook_spec` 并透传。
8. `scripts/probe_repair_nll.py:40-41` — `AutoModelForCausalLM.from_pretrained(..., torch_dtype=...)` 在 transformers≥5 会 warn/失效（`train_sft.py:275-282` 已经用 try/except 兼容了），这里没有。`:61-62` 的 `del model; torch.cuda.empty_cache()` 缺 `gc.collect()`。
9. `scripts/compare_evals.py:35` — `ids = sorted(set(A) & set(B))` 是对的（取交集），但**没有 CI**。E7 报的「均值 +0.022，95% CI [-0.089, 0.144]」和 E10 的三 seed 场景 bootstrap，在 `scripts/` 里**没有任何脚本能复现**。建议把 E10 那个三 seed 聚合 bootstrap 写成一个 `scripts/bootstrap_multi_seed.py`，否则论文里的 CI 数字无法被审稿人复现。
10. `scripts/component_accept.py:24` — `--task-ids` 是必填但**不校验是否 ⊂ dev_sel**。传 train id 就能在 train 上做接受。加 `assert set(ids) <= set(load_splits()["dev_sel"])`。
11. `scripts/route_compare.py:38-41` — `load(a.src)` 被调用 5 次（每次重读全部 repair.json 并重建 profile）。改成 `p0 = load(a.src)` 后用 `copy.deepcopy`。另外 `route_random` 的 seed 是固定的 20261214（`msh/routing.py:34`），单次抽样无法代表 random 基线——正式对比应跑 ≥20 个 seed 并报分布。
12. `scripts/round_teach.py:44-53` — 不校验 `dev["split"]`。若有人跑 `round_devval --split dev_sel`，`round_teach` 会去修 dev_sel 失败（`reference_solution` 抛 PermissionError，全部 status=error）。加 `assert dev.get("split") == "dev_val"`。
13. `msh/sft_data.py:102` — `load_split_map` 的 split tuple 硬编码，漏 `transfer_eval`（见 P1-9）。
14. `msh/pipeline.py:69-70` — `failures` 包含 `stop_reason=="error"` 的轨迹（`msh/backends.py:50-52` 构造的 `success=False`）。这些 0 步轨迹会被送去修复，浪费教师调用并稀释 coverage。过滤 `t.stop_reason != "error"`，并把 error 单独计数。

**Slurm / 资源**

15. `scripts/p1_iter_repair.slurm:9` — `#SBATCH --dependency=afterok:1967872` 是上一次集群会话的**硬编码 job id**，重新提交会永远 pending 或挂在无关作业上。改成注释掉 + 用 `sbatch --dependency=afterok:$JID` 提交时传。
16. `scripts/round1_v5_sft.slurm:18-22` 与 `scripts/round1_v5_lr5e5_sft.slurm:18-22` — 两个作业写**同一个** `data/full/round1_v5_mix.jsonl`。文档声称「同一 v5 数据」，但没有任何校验（无 hash、无 `--skip-if-exists`）。建议 lr5e5 版加 `[ -f data/full/round1_v5_mix.jsonl ] ||` 守卫，或在 summary 里记录 sha256 并在训练前比对。
17. `scripts/g1_eval.slurm:34` — `ADAPTER=${SFT_ADAPTER:-runs/sft/warmstart_r0}`。canonical 是 `runs/sft/warmstart_4b_clean_3ep_12k`（`full_experiment_plan.md` §0）。`warmstart_r0` 是 E1 之前的早期产物，不提交 `SFT_ADAPTER` 就会静默评测错模型。改成 `${SFT_ADAPTER:?}`。
18. `scripts/b2_warmstart.slurm:50` — `rm -rf "$OUT_ROLL"` 直接删掉上一轮的 rollout 目录，**摧毁了 `rollout.py:111` 的 resume 能力**。4 小时跑 174 任务超时后重跑会从零开始。删掉这一行。
19. `scripts/b2_round_smoke.slurm:3,8` — `-p normal_test --time=00:25:00`，但作业内含**两次 vLLM 启动**（`wait_health` 最多 180×5=900s 就占掉 15 分钟）+ 一次 LoRA SFT + 3 次 rollout 阶段。25 分钟不可能完成。`normal_test` 分区通常还有更短的硬杀墙。至少提到 `--time=02:00:00` 并换分区，否则这个 smoke 永远只能验证「脚本能启动」。
20. `scripts/g1_eval.slurm:8` — `--time=00:45:00` 跑 30 题 × 4 workers + vLLM 启动（~5 min）。E10 的完整 30 题评测（1972426）耗时未记录。偏紧。好在 `rollout.py` 有 resume，重提交能续。
21. `scripts/eval_matrix.slurm:11` — `set -e`（缺 `-u -o pipefail`），与 `round_cycle.slurm:11` 的 `set -euo pipefail` 不一致。
22. `scripts/eval_matrix.slurm:41` + `scripts/eval_matrix.py:46-49` — 若 `EVAL_ALIASES` 里的 alias 没有对应的 `--lora-modules`，vLLM 返回 404，`_rollout_one`（`backends.py:49-52`）捕获后返回 `success=False, stop_reason="error"`，**整个 cell 静默报 TGC 0.0**。在 `eval_matrix.py:47` 之后加 `assert sum(r["stop_reason"]=="error" for r in records.values()) == 0`，或至少把 error 计数写进 cell 并在 >0 时 exit 1。
23. `scripts/smoke_full_chain.slurm:25` — smoke 产物写进 `runs/full/smoke_$JOBID`，与正式产物同根目录。`full_experiment_plan.md` §0 说旧 smoke 已归档到 `runs/reference_smoke_*`，但这个脚本仍写 `runs/full/`。改成 `runs/smoke/`。
24. `scripts/sft_diag.slurm:23` — 引用 `data/full/round1_mix.jsonl`，即 **E6 那个 dev_val 污染、已标记 `invalid_for_official_protocol` 的混合数据**。虽只是 1 步诊断，但保留这条路径有误用风险。加注释或改用 `round1_repair_only_mix.jsonl`。
25. `scripts/f0_rollout.slurm:45,48` — 把 metrics 写进 rollout 目录（`$OUT/train_h0.metrics.json`）。目前安全（`evaluate._load` 要求 `task_id` 键、`compare_evals.load` 要求 `task_id`+`success`），但很脆弱。写到 `$OUT/../metrics/` 下。
26. 全部 33 个 slurm 的 `MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH` 和 `-o/-e` 日志路径都是**硬编码的他人集群路径**，且 `MSH` 不接受覆盖（不是 `${MSH:-...}`）。GitHub 镜像上这些脚本无法在任何其他机器运行。建议统一改成 `MSH=${MSH:?set MSH}` + `-o runs/logs/%x_%j.out`，并把 `-o/-e` 改成相对路径（Slurm 会在提交目录解析）。
27. `scripts/round_cycle.slurm` 缺 `round_harness_probe`（pilot 版 `:93` 有），所以非 pilot 的正式 round 里 H 外化候选**永远不会被提出**。补上。
28. `scripts/round_resume_stage_c.slurm:47,49` 与 `round_lr5e5_replay.slurm:49,51,55` — `--out-root "$MSH/project/msh/runs/full"` 硬编码，忽略 `OUT_ROOT`。若 run 建在别的 root 下会读写错位置。改成 `${OUT_ROOT:-$MSH/project/msh/runs/full}`。
29. `scripts/p1_iter_repair.slurm:44-45` — `EXTRA` 先设 `--max-fix 3`，若 `REPAIR_ITERATIVE=1` 又改成 `--max-fix 2`。E5 用的是 3。删掉 `:45` 这行。
30. `scripts/smoke_vllm.slurm:3,28,29` — `-p gpu_v100` + `float16` + `XFORMERS` + `--enable-chunked-prefill`。V100 不支持 bf16，chunked prefill + XFORMERS 组合在旧 vLLM 上可能不支持。`--time=00:15:00` 而 `wait_health` 是 120×5=600s。建议加 `--no-enable-chunked-prefill` 默认。
31. `scripts/g1_rollout.slurm:40` 用 `--gpu-memory-utilization 0.90`，其他都是 0.80。不影响正确性但会挤占同节点其他作业。

**测试覆盖**

32. `tests/` 里**没有任何测试覆盖**：`evaluate.py --compare` 的配对 bootstrap（正是 P0-6 的位置）、`compare_repairs.summarize`、`build_round1_sft`、`round_train` 的 routing 过滤、`probe_repair_nll` 的切片、`build_round_data` 的 split/replay 过滤。`test_full_framework_core.py:396-419` 测了 `select_clean_repairs` 本身，但没测「谁调用它」——所以 P0-1 逃过了测试。
33. `tests/test_sft_export.py:8`、`tests/test_infopolicy.py:9`、`tests/test_vllm_scorer*.py` 都用 `pytestmark = skipif(...)` 依赖本地模型/数据。**在没有 GPU/数据的机器上 `pytest -q` 全绿但关键路径全被跳过**。建议在 CI 里加一条「收集到 0 个 skip」的检查，或把 tokenizer 换成 `tests/test_bugfixes_20261217.py:90` 里那种 `_CharTokenizer` 假实现（那个测试已经证明了这条路可行）。
34. `tests/test_train_sft_truncate.py:14,22` 依赖 `_truncate_head_tail` 在 `weights=None` 时返回 2-tuple。这个「历史双返回值 API」和 `train_sft.py:170` 的 3-tuple 调用并存，容易在重构时破裂。统一成 3-tuple 并更新测试。

---

# 四、总体判断

**做得好的部分**：`msh/infopolicy.py` 的 reference-solution 权限门（`REFERENCE_SPLITS=("train","dev_val")` + PermissionError + 测试）设计正确且有测试；`train_sft.py` 的 `weighted_causal_lm_loss` 归一化修正（`:74-77`）和 `model_accepts_loss_kwargs=False`（`:251`）都有回归测试；`tests/test_bugfixes_20261217.py` 的 6 个回归测试质量很高；`msh/counterfactual.py:26-31` 把 timeout 计入 Q̂ 分母是正确的；split 层面我逐条核对过，**A/B 两线的 train/dev_val/dev_sel 与 test_normal/test_challenge 零重叠，test 集本身没有泄漏**。

**最需要立刻处理的三件事**：
1. **补 warm-start-only 续训对照臂**（P0-8）。没有它，E7–E11 的所有 dev_sel 数字都无法归因到「修复数据」而不是「多训 1 epoch」。这一个实验的成本约 10 分钟 SFT + 3×30 rollout，是当前性价比最高的实验。
2. **修 P0-1（闭环 SFT 无 replay/split 过滤）+ P0-2（两个 slurm 缺 `MSH_STUDENT`）**。这两个都是「静默产出错误结果」类型，前者会重演 E6 污染，后者会让 2×2 完全无效。
3. **把 2×2 交互项和配对 CI 真正接进 `eval_matrix.py`**（P0-9）。`msh/evaluation.py` 已经实现并测试过，只是没人调用；同时所有 2×2 作业硬编码 `--harnesses H0`，交互项恒为 0——论文里「模型内化 × harness 外化协同」的核心量化指标目前是空的。

**关于「把 smoke 当正式结果」的具体风险点**：`p2_arms.slurm`（唯一的 P2 臂对比，配置就是协议里的 smoke 档 m=n=1/5 状态，且 `compare_repairs.py` 无 CI 无面板校验）、`b2_round_smoke.slurm`（默认 θ0 是 1 步诊断 adapter，`normal_test` 25 分钟必被杀）、`smoke_full_chain.slurm`（写进 `runs/full/`）。这三处是最容易被误引用的。