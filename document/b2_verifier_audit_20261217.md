# B2 Verifier 风险逐项核对（2026-12-17，GPT 第二轮审查）

> 对照 `document/GPT-advice/MSH_AppWorld_020_Audit_and_Optimization_Plan.md` §4.1。
> 原则：只在源码/任务数据中确认后修改；理论风险但当前实现已覆盖的，记录"不改"的理由。

| 族 | GPT 风险 | 核对结果 | 处理/证据 |
|---|---|---|---|
| h2 | 最少支付算法与 API 约束不一致；浮点余额不归零 | 已用整数分表示起始净额，并用零和子集 DP 求精确最少支付数；最终余额按分检查 `<=0.02` | 不改算法；`h2d8a4c_*/ground_truth/evaluation.py` 已如此实现 |
| m1 | 新标签可能已存在，合法复用被拒 | setup 显式检查 `new_label` 不存在（`Fail(3)`），并检查 `source_label` 存在 | 不改；`msh_dev_todoist_focus.py` |
| p4 | 同名不等于同一实体；保留最小 ID 可能不是题意 | 目标组还要求包含唯一 marker `msh-merge-*`；题面明确保留最小 ID、关系取排序并集；另有带 marker 的非重复 decoy | 不改语义；`msh_dev_phone_contact_merge.py` |
| s7 | 金额/描述相同不一定是重复支付 | 题面明确重复键为 payer+receiver+amount+description；保留最早、其余标记 deleted；唯一支付 decoy | 不改语义；`msh_dev_splitwise_payment_dedupe.py` |
| s9 | 同上，支出重复 | 题面明确重复键为 description+amount+payer+debtor set；唯一支出 decoy | 不改语义；`msh_dev_splitwise_expense_dedupe.py` |
| f6 | 重命名冲突/循环/临时文件 | setup 只生成线性 old→new 映射，目录中不预置目标名；manifest 本身保留；负例覆盖错目标、改 manifest、rename decoy | 不改；`msh_dev_file_manifest_rename.py`、`negative_verifier_file_manifest_rename.log` |
| t3 | "所有项目"与"两个指定项目"冲突 | 已改为题面只点名两个新建项目；setup 只在这两个项目建目标；新增第三个项目的逾期 decoy，验证范围外任务不被修改 | 已修；`msh_dev_todoist_multiproject_overdue.py`、负例重跑 |
| 7b/f5/e2 | 换行归一化可能掩盖真实错误 | 只对“文本文件末尾换行”做 `rstrip("\n")`；仍逐行比较内容、目标集合、额外文件；负例覆盖错字段、多行、错内容、额外文件 | 已修；三族负例/替代解重跑通过 |
| p3 | 15 分钟窗口闭包/端点/跨午夜 | 已明确为“排序后与前一个 alarm 的间隔 ≤15 分钟则禁用，>15 分钟开新簇”；setup 只生成同日两个独立簇；负例覆盖禁用最早、禁用孤立 alarm、改其他字段 | 已修并重生成；`msh_dev_phone_alarm_conflict.py` |
| h1/5e | 题面排序/分隔符 | h1 已写 `- [ ] <task_title>`、按 title 排序；5e 已写“按字母排序、每行一个” | 已核对/5e 已修 |

## 实例级检查

新增 `scripts/audit_b2_instances.py`，对全部 180 条实例执行：

- specs/solution/evaluation 存在、`validation_passed=true`；
- 目标 private 列表非空；
- verifier 拒绝“不做任何修改”的初始状态。

结果：`n_tasks=180`、`n_errors=0`、`n_noop_rejected=180`。

产物：`manifests/b2_instance_audit.json`、`logs/ext30_instance_audit.log`。

## 仍需注意

- 每个族的负例/替代解仍以 `_1` 为代表；其余 5 条由生成时逐实例参考解验证覆盖，但没有逐实例手工负例。这是当前成本下的明确边界，不把它宣称为"180 条都做了负例"。
- 合法替代解目前多数是逆序/分批顺序不同，尚缺“分类后批量执行 vs 边检索边处理”等结构性不同的实现；这是 P1 项。
- h2 的最优支付 DP 与参考解独立重算，但未做外部 oracle 的随机小规模穷举交叉验证；当前 DP 本身是穷举子集，等价于精确解。
