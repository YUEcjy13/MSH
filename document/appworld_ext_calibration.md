# AppWorld 扩展数据：学生/教师小规模校准 smoke

> 目的：在修订后的 9 族扩展数据上做一次**小规模**学生/教师校准，检查任务难度层次和可解性，不把结果当作 MSH 方法有效性证据。
>
> 边界：全部使用 AppWorld 0.2.0.dev0 开发 root 中的扩展任务；**未读取官方 test_normal / test_challenge**；未训练模型、未做 SFT。
>
> 覆盖汇总（2026-12-17）：前 20 族已完成 smoke，学生 9/38 = 23.7%（第一批 5/27、第二批 1/6、第三批 3/5），教师 18/20 = 90%（7/9、6/6、5/5）。最后 10 族尚未校准；所有比例都只是 1–3 条/族的 smoke，无置信区间，不能外推为族级或 30 族结论。

## 1. 实验配置

| 项 | 值 |
|---|---|
| 数据 | 前 20 族扩展任务；第一批 3 条/族，第二、三批各 1 条/族；最后 10 族未校准 |
| 学生 | Qwen3-4B-Instruct-2507，本地 vLLM 0.10.2，bf16，temperature 0.2 |
| 教师 | DeepSeek-V4.1-Flash（火山方舟），thinking enabled，reasoning effort low |
| Harness | AppWorld 0.2.0 官方风格 simplified ReAct code prompt，最多 25 步 |
| 学生样本 | 9 族 × 前 3 条 = 27 条任务 |
| 教师样本 | 每族第 1 条 = 9 条任务；H2 首次 429，重跑一次；5E 首次失败后用 trace 重跑一次 |
| 评测 | `world.evaluate()` 的 verifier success，同时记录步数、stop reason、verifier test 数 |

学生命令：

```bash
# 27 条，单独 Slurm 作业；日志见 logs/ext9_calib_1976608.out
CALIB_OUT=$BASE/runs/ext9_calib_student_all27 \
CALIB_TASK_IDS=<27 ids> CALIB_MAX_STEPS=20 \
  sbatch --export=ALL extension/appworld-dev/scripts/calibrate_9family_student.slurm
```

教师命令：

```bash
APPWORLD_ROOT=$BASE/root PYTHONPATH=$BASE/repo/src:$BASE/repo MSH_PROXY="" \
  $BASE/env/bin/python $BASE/scripts/calibrate_families.py \
  --policy teacher --task-ids <task_id> --out $BASE/runs/ext9_calib_teacher_deepseek \
  --max-steps 25 --max-tokens 1500 --temperature 0.2
```

## 2. 学生结果（27 条，3 条/族）

总体：**5/27 = 18.5%**。

| 难度 | 成功/总数 | 成功率 |
|---|---:|---:|
| easy | 3/9 | 33.3% |
| medium | 2/12 | 16.7% |
| hard | 0/6 | 0% |

逐族：

| 族 | 难度 | 学生成功 | 学生步数均值 | 教师成功（1 条） | 教师步数 |
|---|---|---:|---:|---:|---:|
| 4c8e2a7 | easy / transfer | 2/3 | 11.0 | 1/1 | 8 |
| 9a1c4e2 | easy | 1/3 | 9.7 | 1/1 | 7 |
| e1a7c3d | easy | 0/3 | 12.0 | 1/1 | 11 |
| 7b2d9f1 | medium | 1/3 | 12.0 | 1/1 | 19 |
| e2f4b8a | medium | 0/3 | 15.7 | 1/1 | 13 |
| m1c9d5e | medium | 1/3 | 14.3 | 1/1 | 14 |
| 5e3a9d2 | medium | 0/3 | 9.7 | 0/1（trace 重跑 1/1） | 10/11 |
| h1b6e2f | hard | 0/3 | 15.0 | 1/1 | 13 |
| h2d8a4c | hard | 0/3 | 16.3 | 0/1（25 步上限） | 25 |

学生 stop reason：24 条 `completed`，3 条 `max_steps`。**完成调用不等于 verifier 成功**，这是失败分析的主要信号。

## 3. 教师结果（9 条，1 条/族）

首次运行：**7/9 = 77.8%**。

| 难度 | 成功/总数 | 成功率 |
|---|---:|---:|
| easy | 3/3 | 100% |
| medium | 3/4 | 75% |
| hard | 1/2 | 50% |

- 5e3a9d2 首次完成但 verifier 失败；单独 trace 重跑后成功（11 步），说明不是 verifier 误拒，而是同任务采样/执行差异。
- h2d8a4c 在 25 步上限内未完成；这是唯一一个教师也明显吃力的任务，符合“精确最少支付 + 账本计算”的 hard 定位。
- 教师失败/上限主要集中在 medium 的 5e 和 hard 的 h2，不是所有任务都“教师一眼会”。

### 3.1 第二批 6 族的 teacher smoke（未完成学生校准）

在 15 族扩展后，又对第二批 6 族各跑了 1 条 teacher smoke：

| 族 | teacher 结果 | 说明 |
|---|---|---|
| t1a4c7e | 成功 | 15 步 |
| p3c6e9a | 成功 | 8 步 |
| p4d8f1c | 成功 | 12 步 |
| s6d9a3f | 成功 | 11 步 |
| f3b7d2a | 重放成功 | teacher trace 在当前任务上重放并通过 4/4 verifier；先前结果文件失败来自旧任务/采样状态，不计为不可解 |
| f8c2e5b | 重跑成功（14 步） | 初次失败是 manifest 末尾换行；Verifier 已改为忽略末尾换行 |

第二批学生 smoke 已在 gpuB 的 `1977241` 上完成（H100，1 条/族）：

| 族 | 学生结果 | 学生步数 | stop reason | 教师结果 |
|---|---|---:|---|---|
| t1a4c7e | 失败 | 10 | completed | 成功 |
| f3b7d2a | 失败 | 20 | max_steps | 重放成功 |
| p3c6e9a | 失败 | 8 | completed | 成功 |
| p4d8f1c | 成功 | 15 | completed | 成功 |
| f8c2e5b | 失败 | 6 | completed | 重跑成功 |
| s6d9a3f | 失败 | 12 | completed | 成功 |

第二批学生 **1/6**；教师 **6/6**。这说明第二批整体对学生仍偏难，且 `completed` 不等于 verifier 成功。该结果仍只是 1 条/族 smoke，不能作为族级难度结论。

之前用于监控的 monitor 在作业结束前到期/未正确送达事件，导致没有自动提示；结果文件本身已完整落盘。

### 3.2 第三批 5 族的 teacher smoke

| 族 | teacher 结果 | 步数 |
|---|---|---:|
| t2d5e8a | 成功 | 12 |
| f4a7c2d | 成功 | 13 |
| s7b3d6e | 成功 | 13 |
| q1c4e7f | 成功 | 13 |
| v1e6c3a | 成功 | 10 |

第三批学生 smoke 已在 gpuB 的 `1977340` 上完成（H100，1 条/族）：

| 族 | 学生结果 | 步数 | stop reason | 教师结果 |
|---|---|---:|---|---|
| t2d5e8a | 成功 | 12 | completed | 成功 |
| f4a7c2d | 失败 | 7 | completed | 成功 |
| s7b3d6e | 失败 | 9 | completed | 成功 |
| q1c4e7f | 成功 | 12 | completed | 成功 |
| v1e6c3a | 成功 | 10 | completed | 成功 |

第三批学生 **3/5**；教师 **5/5**。这是 1 条/族 smoke，不能作为族级难度结论。

监控问题：作业在 gpuB 排队时间超过 monitor 的 30 分钟有效期，monitor 先过期，作业随后才启动；结果文件完整落盘，不是作业失败。

## 4. 初步解释

1. **难度排序方向正确**：学生 easy 33.3% > medium 16.7% > hard 0%，但样本量很小，不能给出置信区间或稳定结论。
2. **学生不是“完全不会”**：4c 2/3、9a 1/3、7b 1/3、m1 1/3 有成功，说明任务可解且不是全靠猜；但整体 18.5% 明显低于教师。
3. **完成 ≠ 正确**：学生 24/27 正常调用 `complete_task`，但只有 5 条通过 verifier。很多失败是状态副作用、目标集合错误或任务未真正完成，而不是 API 不会调用。
4. **教师也有任务级难点**：5e 需要多阶段派生对象，h2 需要精确最少支付；这两个族应继续重点看失败轨迹，而不是简单重标难度。
5. **4c 与 9a 同语义族**：学生 4c 2/3、9a 1/3；这支持把 4c 作为 transfer eval，而不是未见场景证据；样本太小，不能据此判断迁移增益。

## 5. 不能从这次 smoke 得出的结论

- 不能给出稳定的 TGC/SGC、置信区间或“MSH 有效/无效”结论；
- 不能因为学生 0/3 就把某个族改 hard，也不能因为教师 1/1 就改 easy；
- 不能把 27 条学生 rollout 当作正式评测；它们是校准样本；
- 不能把教师 5e 的一次失败当成 verifier 误拒；trace 重跑已成功；
- 不能把 4c 的 transfer 表现当作未见场景泛化。
- 采样波动明显：e1a7c3d 在 27 条批次中 0/3，但单独 trace 重跑 1/1；教师 5e 首次 0/1、trace 重跑 1/1。1 条/族的教师结果只能作为可解性 smoke，不能用于族级难度排序。

## 6. 下一步

1. 对 h2、5e 各取 2–3 条失败/成功轨迹做逐步失败类型标注（定位、API 选择、状态副作用、计算、提前完成）。
2. 学生扩展到每族 3 条 × 2 个 seed（54 条）后，再比较难度层成功率；仍不用于 MSH 结论。
3. 教师对 h2 放宽步数到 35，确认是“不会”还是“步数不够”；对 5e 做 3 条复测。
4. 只有在失败类型和难度校准稳定后，才决定是否调整 `family_metadata.json` 的 difficulty_label；任何调整同步 task metadata 和 `document/appworld_ext.md`。
5. 30 族仍按 9→15→30 渐进，不一次性批量生成。

## 7. 产物

```text
extension/appworld-dev/scripts/calibrate_families.py
extension/appworld-dev/scripts/calibrate_9family_student.slurm
extension/appworld-dev/scripts/aggregate_calibration.py
extension/appworld-dev/runs/ext9_calib_student_all27/
extension/appworld-dev/runs/ext9_calib_teacher_deepseek/
extension/appworld-dev/runs/ext9_calib_teacher_trace/
extension/appworld-dev/runs/ext9_calib_student_trace/
extension/appworld-dev/runs/ext9_calibration_summary_27.json
extension/appworld-dev/logs/ext9_calib_1976608.out
extension/appworld-dev/logs/ext9_calibration_summary_27.log
```
