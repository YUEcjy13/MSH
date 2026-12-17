# GPT 审查意见核对与修复记录（2026-12-17）

> 输入：`document/GPT-advice/analysis_2026-12-17.md`（基于 commit `cb6c6cd`，当时 B 线为 20 族 / 72 条）。
> 本文逐条对照当前代码与数据，记录"属实、部分属实、不属实"以及实际修复。所有修改均在本项目内。

## 1. 结论先行

- A 线代码中 **H1、H2、H4、H5、M1、M11、M13、M14 属实**，已修复并补回归测试；当前 `pytest` 为 85 passed / 4 skipped。
- **H3（L4 hardcode audit_ok）部分属实但不是数据泄漏**：L4 的教师动作是方法定义的高档帮助，动作本身经过环境反事实验证；它不进入 prompt 的隐藏答案。已保留该语义，不使用 `audit_ok=False` 把 L4 误判为泄漏。
- **κ 按 token 归一化不是实现 bug**：方法文档 §4.4 明确把序列级 κ 除以动作 token 数用于跨状态比较（示例 `12.12/120≈0.10`）。GPT 指出的"稀有度被除以 token 数"是理论层面的可争议点，不是代码偏离文档；本轮不改口径，留作 RQ1 的消融。
- B 线在 `cb6c6cd` 的 72 条版本上确有 s7 空检查、e2 末尾换行、5e 排序/分隔符、t1/t2/t3 预存任务污染等问题；当前已修复并扩到 **30 族 / 180 条（每族 6 条）**。
- GPT 关于"72 条只有 35 条唯一指令"的判断在旧版本属实；当前 180 条中唯一指令 167 条（92.8%），初始状态哈希 180/180 唯一。

## 2. 代码逐条核对

| 编号 | GPT 判断 | 核对结果 | 处理 |
|---|---|---|---|
| H1 | 路由 key 是簇 ID，修复按 category 查 | 属实。`cluster.py` 可产生 `cat#2` / `cat#split2`，`pipeline.update_model` 用 `r["category"]` 查 routing | 用 catalog evidence 建 `(task_id, category) -> cluster_id` 映射；SFT 的 `cluster_by_task` 也写簇 ID；新增 `test_internalize_uses_cluster_id_not_category` |
| H2 | 续写 worker 不传模型 alias | 属实。`worker.student(temperature=...)` 只读环境变量；Stage C 环境仍是 theta0 | `estimate_q/_continue/worker` 增加 `model_name`，`Repairer` 与 `RepairBackend/round_teach/repair_demo` 传入 alias；新增 alias 传播测试 |
| H3 | L4 硬编码 `audit_ok=True` | 部分属实。确实硬编码，但 L4 是方法定义的高档帮助，动作经环境验证，不是 prompt 泄漏 | 保留；在本文说明。若审稿要求，可把 L4 单独标记为"teacher-action supervision"做消融 |
| H4 | 训练 returncode=0 即 accepted | 属实。`backends.TrainingBackend` 只看子进程退出码，round 也没有 dev_sel 接受门 | `PipelineBackends.accept_model` 增加可选 paired dev_sel 门；负增益时候选 adapter 不推进、`accepted=False`；新增回滚测试。脚本级完整接入留给 GPU runner |
| H5 | 超时/崩溃从 Q 分母剔除 | 属实。`QEstimate.q = successes / n_valid` | 改为 `successes / (n_valid + errors)`；新增 `1 成功 + 3 超时 => 0.25` 测试 |
| M1 | `hasattr(self.b, "harness")` 检查对象错 | 属实。harness 属于 train backend，不在 PipelineBackends | 改为绑定到 `self.b.train`；同簇组件清理现在能拿到 harness |
| M11 | SFT 标签不含 `<|im_end|>`，find 从 0 开始 | 属实 | 标签显式加入每个 assistant turn 的 `<|im_end|>`；非 assistant 消息推进搜索游标，避免命中 few-shot 示例；新增字符级 tokenizer 测试 |
| M13 | hook 文本写进 step.output 导致 replay mismatch | 属实。原 rollout 记录 hook 后输出，replay 未应用 hook | replay 前缀时对 observation 应用同一个 `obs_hook`，再比较输出；同一条轨迹的 hook 状态从头消费，语义一致 |
| M14 | 教师 meter 累计值重复求和 | 属实。每条 repair 的 `cost.teacher` 是累计 meter，`compare_repairs.py` 再跨轨迹求和会重复 | `Repairer` 在每次 repair/iterative 开始时取 meter 快照，返回增量；保留累计值仅作运行级展示 |
| κ 归一化 | 稀有度也被除以 token 数，L0 几乎必胜 | 代码与文档一致（文档明确按 token 归一化），不是实现 bug；但"是否应只归一化依赖度"是有效理论问题 | 本轮不改口径；在分析中登记为 RQ1 消融（序列级 κ vs 每 token κ） |

## 3. 统计与实验判断

GPT 对 A 线统计功效的判断基本成立：dev_sel 30 题、单次 SD 约 10pp，MDE 约 20pp；lr5e5 的 +7.8pp 置信区间跨零；训练 seed 未变。这些是**实验设计问题，不是代码 bug**，不能在本次数据整理中通过改代码解决。

可执行的部分：

1. 不再把 lr5e5 或单轮结果称为"方法有效"；正式结论只认配对场景 bootstrap CI 下界 > 0。
2. 下一轮 A 线实验固定"仅 warm-start 续训 / +修复不加权 / +修复 κ 加权"三臂，并让训练 seed 与 rollout seed 都变化。
3. 评测增加局部指标"留出失败状态的无帮助修复率"，dev_sel 只做最终确认；在跑之前写死候选数与停止规则。
4. ACE（Agentic Context Engineering）纳入外化基线；这是文献对照缺口，不是当前代码错误。

## 4. B 线数据修复

| 问题 | 状态 | 证据 |
|---|---|---|
| s7 的 group 检查用了上一循环的 `updated`，实际为空检查 | 已修：先取 Payment 变更，再检查 group_id | `msh_dev_splitwise_payment_dedupe.py`、负例重跑通过 |
| e2 index 逐字节比较，合法末尾换行被拒 | 已修：`rstrip("\n")`；替代解显式带换行 | `negative_verifier_file_inbox.log` |
| f5 region CSV 同类末尾换行误拒 | 已修并重生成 | `negative_verifier_file_csv_split.log` |
| 7b 备份文件逐字节比较误拒末尾换行 | 已修；教师重跑 12 步成功 | `negative_verifier_cross_app_final.log` |
| 5e 归档笔记未写明排序与分隔符 | 已修：题面写明按字母排序、每行一个；setup/solution 同步排序 | `msh_dev_note_archive.py` |
| s6 未说明四舍五入 | 题面改为"rounded to the nearest cent" | `msh_dev_splitwise_refund.py`、`specs.json` |
| t1/t2 复用已有项目，预存任务会污染目标集合 | 已改为创建专用项目与 section，项目内只有受控任务 | `msh_dev_todoist_overdue.py`、`msh_dev_todoist_triage.py` |
| t3 题面说"所有项目"，但只把新建项目任务当目标 | 已改为题面只点名两个新建项目；solution 也只处理这两个项目 | `msh_dev_todoist_multiproject_overdue.py` |
| v1/p4 "缺 decoy" | 不属实：v1 有同发送者不同描述的 decoy，p4 有带标签但非重复的 decoy。已保留并核对 | `msh_dev_venmo_request_deny.py`、`msh_dev_phone_contact_merge.py` |
| 指令/初始状态多样性 | 新增审计：指令唯一率 92.8%，初始状态 180/180 唯一；5 对高 API 重叠中 4 对同 split，4c/9a 为显式 transfer | `scripts/audit_b2_diversity.py`、`manifests/b2_diversity_audit.json` |

数据规模从 102 条扩到 180 条（30 族 × 6 条），全部任务重新生成并通过参考解、no-op、负例、替代解、split、generator、语义、参考解 API 与多样性审计。

## 5. 尚未完成

- `accept_model` 目前只是 pipeline 钩子；正式 A 线 round runner 还没有接入 dev_sel 配对接受，需在 GPU 执行脚本里实现。
- κ 的序列级 vs 每 token 口径尚未做实验对照。
- L4 teacher-action supervision 的消融尚未做。
- B 线 180 条版本的 30 族校准已完成（每族 1 条）：学生 12/30 = 40.0%（easy 3/6、medium 6/16、hard 3/8），教师 30/30；1 条/族仍不足以区分 medium/hard，完整校准待每族 3 条 × 2 seed。

## 6. 第二轮 GPT 审查（AppWorld 0.2.0 Audit Plan）的处理

| 问题 | 处理 |
|---|---|
| §3.1 的 48/66/66 与难度条数 60/72/72 不一致 | 以实际 manifest 重算：修正为 train 84、dev 90、eval 6；旧数字是 102 条版本与手工拷贝的残留 |
| 学生失败数 17 与 12/30 不一致 | 改为 18；旧表是 13/30 版本 |
| 训练池只有 8 族 / 48 条、只覆盖 4 个应用 | 重新划分：train 14 族 / 84 条，覆盖全部 7 个应用并含 7b/h1 两个跨应用族；dev 15 族 / 90 条（6 dev_val + 9 dev_sel）；eval 只保留 4c transfer 6 条 |
| pilot_eval 占用 60 条内部开发 | 取消 pilot_eval 角色，改为 ext_train / ext_dev_val / ext_dev_sel；4c 单独 transfer |
| 高风险 verifier | h2 已是整数分 + 零和子集 DP；m1 已有新标签不存在 guard；p4 已有 marker；s7/s9 题面明确重复键；f6 是线性映射；t3 增加第三个项目的逾期 decoy；p3 改为“与前一个 alarm 间隔 >15 分钟开新簇”；7b/f5/e2 只归一化末尾换行 |
| 实例级检查不足 | 新增 `audit_b2_instances.py`：180/180 实例结构完整、目标列表非空、no-op 被拒绝 |
| 版本/暴露不可追溯 | 新增 `b2_snapshot.json`（任务/评测哈希、AppWorld 与 MSH commit）和 `b2_exposure_ledger.json`（当前仅 calibration_smoke，无训练/选择暴露） |
| 能力标签与跨应用缺口 | 增加 `capability_primary/secondary`；跨应用仍只有 2/30，明确列为 P1 缺口，不在本轮无证据批量生成 |
| 完整校准 | 协议与汇总脚本已就绪（30 族 ×3 实例 ×2 seed 学生、30 族 ×3 实例教师）；本轮 GPU 队列/V100 速度不足以跑完，已取消排队作业，当前只有每族 1 条的 30 条 smoke，未冒充完整校准 |

仍未完成、不能宣称已完成：结构性不同的第二类合法替代解、h2 外部 oracle 交叉验证、独立 final 冻结、正式多轮等预算实验。完整校准若尚未跑完，文档会保留“进行中”标记，不把 30 条 smoke 冒充 180 条结论。
