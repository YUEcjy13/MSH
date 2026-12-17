# AppWorld 扩展数据：学生/教师小规模校准 smoke

> 目的：在修订后的 9 族扩展数据上做一次**小规模**学生/教师校准，检查任务难度层次和可解性，不把结果当作 MSH 方法有效性证据。
>
> 边界：全部使用 AppWorld 0.2.0.dev0 开发 root 中的扩展任务；**未读取官方 test_normal / test_challenge**；未训练模型、未做 SFT。
>
> 覆盖汇总（2026-12-17）：30 族均已完成 smoke，学生 13/48 = 27.1%（第一批 5/27、第二批 1/6、第三批 3/5、第四批 4/10），教师 28/30 = 93.3%（7/9、6/6、5/5、10/10）。所有比例都只是 1–3 条/族的 smoke，无置信区间，不能外推为族级或 30 族结论。

## 1. 实验配置

| 项 | 值 |
|---|---|
| 数据 | 30 族扩展任务；第一批 3 条/族（27 条），第二至四批各 1 条/族（6+5+10 条），共 48 条 |
| 学生 | Qwen3-4B-Instruct-2507，本地 vLLM 0.10.2，bf16，temperature 0.2 |
| 教师 | DeepSeek-V4.1-Flash（火山方舟），thinking enabled，reasoning effort low |
| Harness | AppWorld 0.2.0 官方风格 simplified ReAct code prompt，最多 25 步 |
| 学生样本 | 48 条：第一批 27 条 + 第二至四批 21 条 |
| 教师样本 | 30 条（每族第 1 条）；H2、5E、f5、f6 均因 429/verifier 问题重跑 |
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

监控问题：作业在 gpuB 排队时间超过 monitor 的 30 分钟有效期，monitor 先过期，作业随后才启动；结果文件完整落盘，不是作业失败。另发现本集群 `squeue -h -j <id>` 仍会打印 `JOBID ...` 表头，`while [ -n "$(squeue ...)" ]` 会在作业结束后继续空转；等待循环必须过滤 `JOBID` 或改用 `scontrol show job`。

### 3.3 第四批 10 族的 teacher/student smoke

学生作业 `1977448`（gpuB，H100 80GB，vLLM 0.10.2，bf16，最多 25 步）与教师同一组任务各跑 1 条：

| 族 | 难度 | 学生结果 | 学生步数 | stop reason | 教师结果 | 教师步数 |
|---|---|---|---:|---|---|---:|
| f5c8a3d | medium | 失败 | 6 | completed | 成功 | 11 |
| f6d9b4e | medium | 失败 | 14 | completed | 成功 | 11 |
| p6b3d8f | easy | 失败 | 8 | completed | 成功 | 8 |
| q2b7e4c | medium | 失败 | 4 | completed | 成功 | 10 |
| s8e1f6a | medium | 成功 | 11 | completed | 成功 | 12 |
| s9c2f7d | hard | 失败 | 25 | max_steps | 成功 | 14 |
| t3e8b5a | hard | 失败 | 16 | completed | 成功 | 11 |
| t4f9c6b | medium | 成功 | 16 | completed | 成功 | 9 |
| t5a2c7e | easy | 成功 | 15 | completed | 成功 | 14 |
| v2f7a2d | medium | 成功 | 12 | completed | 成功 | 8 |

学生 **4/10 = 40%**：easy 1/2、medium 3/6、hard 0/2；教师 **10/10 = 100%**。教师步数 8–14，学生失败中 s9 达到 25 步上限，其余均为 `completed` 但 verifier 失败，仍是“完成 ≠ 正确”。

本轮发现并修复一个 verifier 误拒：f5 的 region CSV 内容比较是逐字节精确，教师写了合法的末尾换行而被拒绝。改为 `rstrip("\n")` 比较后重生成 3 条 f5，参考解、5 个负例和显式带末尾换行的替代解全部通过；教师重跑 f5 **成功（11 步）**。f6 第一次教师运行是 429 限流，不是任务失败；扩大重试次数后重跑 **成功（11 步）**。

同类问题排查：e2 的 index 文件比较也改为忽略末尾换行（任务数据不变，仅改 verifier），负例与带末尾换行的替代解重跑通过；e2 原有学生失败轨迹不是换行导致，校准记录保留并注明 verifier 已放宽。

## 4. 初步解释

1. **难度方向只部分成立**：30 族 48 条学生 smoke 中，easy 4/12 = 33.3%、medium 8/24 = 33.3%、hard 1/12 = 8.3%；hard 明显更低，但 easy 与 medium 无法区分。样本量很小，且每族条数不等，不能给出置信区间或稳定结论。
2. **学生不是“完全不会”**：4c 2/3、9a 1/3、7b 1/3、m1 1/3、s8 1/1、t4 1/1、t5 1/1、v2 1/1 有成功，说明任务可解且不是全靠猜；但整体 13/48 明显低于教师。
3. **完成 ≠ 正确**：第四批学生 9/10 正常 `completed`，只有 4 条通过 verifier；s9 达到 25 步上限。很多失败是状态副作用、目标集合错误或任务未真正完成，而不是 API 不会调用。
4. **教师也有任务级难点**：h2 需要精确最少支付，25 步内未完成；f5 首轮失败是 verifier 误拒末尾换行，修复后教师成功。任务失败要先区分 verifier 假阴性、教师能力上限和步数预算，不能直接重标难度。
5. **4c 与 9a 同语义族**：学生 4c 2/3、9a 1/3；这支持把 4c 作为 transfer eval，而不是未见场景证据；样本太小，不能据此判断迁移增益。

## 5. 不能从这次 smoke 得出的结论

- 不能给出稳定的 TGC/SGC、置信区间或“MSH 有效/无效”结论；
- 不能因为学生 0/3 就把某个族改 hard，也不能因为教师 1/1 就改 easy；
- 不能把 48 条学生 rollout 当作正式评测；它们是校准样本；
- 不能把教师 5e 的一次失败当成 verifier 误拒；trace 重跑已成功；
- 不能把 f5 的首轮失败当成任务不可解；修复 verifier 后教师成功；
- 不能把 4c 的 transfer 表现当作未见场景泛化。
- 采样波动明显：e1a7c3d 在 27 条批次中 0/3，但单独 trace 重跑 1/1；教师 5e 首次 0/1、trace 重跑 1/1。1 条/族的教师结果只能作为可解性 smoke，不能用于族级难度排序。

## 6. 下一步

1. 对 h2、5e 各取 2–3 条失败/成功轨迹做逐步失败类型标注（定位、API 选择、状态副作用、计算、提前完成）。
2. 学生扩展到每族 3 条 × 2 个 seed（180 条）后，再比较难度层成功率；仍不用于 MSH 结论。
3. 教师对 h2 放宽步数到 35，确认是“不会”还是“步数不够”；对 5e 做 3 条复测。
4. 只有在失败类型和难度校准稳定后，才决定是否调整 `family_metadata.json` 的 difficulty_label；任何调整同步 task metadata 和 `document/appworld_ext.md`。
5. 30 族模板池已生成；下一步是按 split 扩到每族 6 条并冻结 final，不再无证据加族。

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
