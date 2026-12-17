# AppWorld 0.2.0 扩展数据：学生/教师小规模校准 smoke

> 目的：在 30 族 / 180 条扩展池上做一次**小规模**学生/教师校准，检查任务可解性、难度层次和 verifier 质量；不把结果当作 MSH 方法有效性证据。
>
> 边界：全部使用 AppWorld 0.2.0.dev0 开发 root 中的扩展任务；**未读取官方 test_normal / test_challenge**；未训练模型、未做 SFT。
>
> 当前版本：2026-12-17 重新生成 30 族、每族 6 条后的初步校准。每族只取 `_1` 一条，共 30 条；样本量很小，不能给出族级置信区间。

## 1. 实验配置

| 项 | 值 |
|---|---|
| 数据 | 30 族 × 1 条（`<family>_1`），共 30 条；池总规模 180 条 |
| 学生 | Qwen3-4B-Instruct-2507，本地 vLLM 0.10.2，bf16，temperature 0.2 |
| 教师 | DeepSeek-V4.1-Flash（火山方舟），thinking enabled，reasoning effort low |
| Harness | AppWorld 0.2.0 官方风格 simplified ReAct code prompt，最多 25 步 |
| 评测 | `world.evaluate()` 的 verifier success，同时记录步数、stop reason、verifier test 数 |
| 学生作业 | gpuB `1977979`（H100 80GB） |
| 产物 | `runs/ext30_calib_student_all30/`、`runs/ext30_calib_teacher_all30/` |

学生命令：

```bash
CALIB_OUT=$BASE/runs/ext30_calib_student_all30 \
CALIB_TASK_IDS=<30 ids> CALIB_MAX_STEPS=25 \
  sbatch -p gpuB --time=01:30:00 --export=ALL extension/appworld-dev/scripts/calibrate_9family_student.slurm
```

教师命令：

```bash
APPWORLD_ROOT=$BASE/root PYTHONPATH=$BASE/repo/src:$BASE/repo MSH_PROXY="" \
  $BASE/env/bin/python $BASE/scripts/calibrate_families.py \
  --policy teacher --task-ids <30 ids> --out $BASE/runs/ext30_calib_teacher_all30 \
  --max-steps 25 --max-tokens 1500 --temperature 0.2
```

## 2. 总体结果

| 模型 | 成功/总数 | 成功率 | easy | medium | hard |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 12/30 | 40.0% | 3/6 = 50.0% | 6/16 = 37.5% | 3/8 = 37.5% |
| DeepSeek-V4.1-Flash | 30/30 | 100% | 6/6 | 16/16 | 8/8 |

学生失败 18 条，全部 `stop_reason=completed`：不是不会调用 `complete_task`，而是状态副作用、目标集合、排序/格式或计算错误。教师唯一一次失败是 7b 的末尾换行误拒；修复 verifier 后重跑成功（12 步）。

## 2.1 完整校准（尚未完成）

完整协议已写入 `scripts/summarize_calibration_90.py` 和本节：学生 30 族 × 3 个实例 × 2 个 rollout seed（180 次），教师 30 族 × 3 个实例（90 次）。本轮 GPU 队列与 V100 速度不足以在数据冻结阶段跑完，已取消排队作业，避免占用正式实验资源；当前只保留每族 1 条的 30 条 smoke。

跑完整校准时使用：

```bash
# 学生，seed 100 / 101 各一个作业；task ids 为每族 _1.._3
CALIB_OUT=$BASE/runs/ext30_calib_student_90_s100 CALIB_SEED=100 ... sbatch ...
CALIB_OUT=$BASE/runs/ext30_calib_student_90_s101 CALIB_SEED=101 ... sbatch ...
# 教师
... --task-ids <30 families x 3> --out runs/ext30_calib_teacher_90 --seed 100
# 汇总
$BASE/env/bin/python $BASE/scripts/summarize_calibration_90.py   --student-dirs runs/ext30_calib_student_90_s100,runs/ext30_calib_student_90_s101   --teacher-dir runs/ext30_calib_teacher_90 --out runs/ext30_calib_90_summary.json
```

下面的 30 条结果只是初步可解性 smoke，不能替代 3×2 校准，也不能把两者混合统计。

## 3. 逐族结果

| 族 | 难度 | 学生 | 学生步数 | stop reason | 教师 | 教师步数 |
|---|---|---|---|---|---:|---:|
| 4c8e2a7 | easy | 失败 | 9 | completed | 成功 | 10 |
| 9a1c4e2 | easy | 成功 | 9 | completed | 成功 | 9 |
| e1a7c3d | easy | 成功 | 13 | completed | 成功 | 12 |
| p6b3d8f | easy | 失败 | 9 | completed | 成功 | 8 |
| t1a4c7e | easy | 失败 | 12 | completed | 成功 | 12 |
| t5a2c7e | easy | 成功 | 11 | completed | 成功 | 13 |
| 5e3a9d2 | medium | 失败 | 16 | completed | 成功 | 11 |
| 7b2d9f1 | medium | 成功 | 20 | completed | 成功 | 12 |
| e2f4b8a | medium | 失败 | 18 | completed | 成功 | 14 |
| f3b7d2a | medium | 失败 | 22 | completed | 成功 | 12 |
| f4a7c2d | medium | 失败 | 7 | completed | 成功 | 14 |
| f5c8a3d | medium | 失败 | 16 | completed | 成功 | 10 |
| f6d9b4e | medium | 成功 | 13 | completed | 成功 | 11 |
| m1c9d5e | medium | 失败 | 16 | completed | 成功 | 14 |
| p3c6e9a | medium | 失败 | 14 | completed | 成功 | 10 |
| q1c4e7f | medium | 失败 | 7 | completed | 成功 | 10 |
| q2b7e4c | medium | 成功 | 12 | completed | 成功 | 12 |
| s8e1f6a | medium | 失败 | 10 | completed | 成功 | 13 |
| t2d5e8a | medium | 成功 | 12 | completed | 成功 | 12 |
| t4f9c6b | medium | 成功 | 13 | completed | 成功 | 12 |
| v1e6c3a | medium | 成功 | 9 | completed | 成功 | 9 |
| v2f7a2d | medium | 失败 | 10 | completed | 成功 | 8 |
| f8c2e5b | hard | 失败 | 17 | completed | 成功 | 11 |
| h1b6e2f | hard | 成功 | 18 | completed | 成功 | 14 |
| h2d8a4c | hard | 失败 | 16 | completed | 成功 | 14 |
| p4d8f1c | hard | 失败 | 14 | completed | 成功 | 11 |
| s6d9a3f | hard | 成功 | 14 | completed | 成功 | 14 |
| s7b3d6e | hard | 失败 | 12 | completed | 成功 | 11 |
| s9c2f7d | hard | 成功 | 14 | completed | 成功 | 13 |
| t3e8b5a | hard | 失败 | 17 | completed | 成功 | 11 |

## 4. 本轮修复与观察

1. **f5 / 7b / e2 的末尾换行**：教师/学生暴露了文本文件逐字节比较过严。f5 的 region CSV、7b 的备份文件、e2 的 index 都改为 `rstrip("\n")` 比较；合法替代解显式带末尾换行并通过，负例仍全部拒绝。7b 教师重跑成功。
2. **t1/t2/t3 的预存任务污染**：改为创建专用项目（t1/t2）或只点名两个新建项目（t3），避免“已有逾期任务”被题面要求修改却不在 verifier 目标集合中。
3. **5e 排序、s6 四舍五入**：题面写明排序/分隔符/舍入，setup/solution 同步。
4. **s7 group 检查**：先取 Payment 变更再检查 group_id，不再是上一循环的空 `updated`。
5. **教师全过**：30/30；但教师是强模型，不能据此认为任务简单。学生 12/30，且 hard 37.5% 与 medium 37.5% 相同，说明当前 1 条/族的 smoke 无法区分 medium 与 hard；需要每族 3 条 × 2 seed 才能做难度校准。
6. **与旧版不可直接比较**：180 条版本重新生成了所有任务实例，路径、标签、marker、标题等参数也随机化；旧 102 条版本的 13/48、28/30 只能作为历史记录，不能和新结果配对。

## 5. 不能从这次 smoke 得出的结论

- 不能给出稳定 TGC/SGC、置信区间或“MSH 有效/无效”结论；
- 不能因为学生 0/1 就把某族改 hard，也不能因为教师 1/1 就改 easy；
- 不能把 30 条学生 rollout 当作正式评测；
- 不能把 hard 与 medium 同成功率解释为“难度标签错误”，样本只有 1 条/族；
- 不能把 4c 的 transfer 表现当作未见场景泛化。

## 6. 下一步

1. 每族 3 条 × 2 个训练/采样 seed（180 条学生）后，再比较难度层成功率；仍不用于 MSH 结论。
2. 对 h2、5e、f3、e2 等失败族做逐步失败类型标注（定位、API 选择、状态副作用、计算、提前完成）。
3. h2 在当前 25 步预算内 14 步成功；仅对失败实例做补充步数诊断，不把单次失败当作能力上限。
4. 只有在失败类型和难度校准稳定后，才决定是否调整 `family_metadata.json` 的 difficulty_label；任何调整同步 task metadata 和 `document/appworld_ext.md`。
5. 180 条模板池已生成；下一步只用池外新族构建 final，不再在现有池上无证据加条数。

## 7. 历史记录（102 条版本，已作废）

在 30 族 × 3 条（102 条）版本上曾得到：学生 13/48 = 27.1%（easy 4/12、medium 8/24、hard 1/12），教师 28/30 = 93.3%。该版本的 f5、e2、7b、t1/t2/t3 等任务已被修复并重新生成，数字不能与当前 180 条版本配对或合并。
