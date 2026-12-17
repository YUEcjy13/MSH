# AppWorld 扩展数据集构建记录

> 状态：20 族扩展批次（9 + 6 + 5）已完成生成与审计（2026-12-17）；30 族目标尚未冻结。本文件随构建进度持续更新，作为论文中扩展数据集的披露依据。
>
> 边界：扩展数据全部在独立 AppWorld 0.2.0.dev0 开发栈中生成，**不修改、不混入官方 train/dev/test_normal/test_challenge**；pilot 的 `eval` 族只是扩展池内部的开发留出，不是最终评测集。最终扩展集另行冻结，与 pilot、官方 test 均隔离。

## 1. 目标与约束

### 1.1 为什么要扩展

官方 AppWorld 0.1.3 / 0.2.0 的公开任务只有 13 个 **YAML 应用组合文件**，且大量集中在 `file_system`、`phone`、`venmo`、`simple_note`、`spotify` 的组合上。对于 MSH 的协同进化实验，这会带来三个问题：

1. 场景覆盖不足，模型学到的可能只是少数应用的固定套路；
2. 官方 train 90 题 / 30 场景，dev 57 题，按场景 bootstrap 的置信区间很宽，难以稳定判断 5–8 pp 的轮级增益；
3. 扩展任务若直接复制官方场景，会让“未见场景迁移”与“同分布记忆”无法区分。

因此扩展集的目标不是简单增加题量，而是：

- 增加**应用组合与操作语义**的多样性；
- 每个难度层都有足够多的独立模板族；
- 每道题都有可执行参考解、状态 verifier、负例与替代解检查；
- 与官方任务在场景、对象和操作上保持可辨识的差异；
- 最终扩展集独立冻结，不参与方法选择，也不与官方 test 混报。

### 1.2 硬约束

- 只使用 AppWorld 0.2.0.dev0 开发副本：`extension/appworld-dev/`。
- 不使用 `amazon`、`gmail` 等 Challenge 未见应用作为训练/教学/验收场景；保留 Challenge 的未见应用设定。
- 不使用官方 `test_normal` / `test_challenge` 的任务、列表、分数或任何信息。
- 扩展任务按**模板族**划分 split；同一族的全部实例必须落在同一 split，避免同模板泄漏。
- 扩展 `eval` 只用于扩展池内部的开发留出；最终扩展测试集在方法锁定后单独生成/冻结。
- 不使用旧 0.1.3 的轨迹、adapter、F0 或 warm-start 数据；所有 0.2.0 产物重新生成。

## 2. 场景选择原则

### 2.1 与官方场景的差异

官方公开生成器覆盖的 13 个 YAML 应用组合文件为：

```text
file_system
file_system__phone__venmo
file_system__simple_note
file_system__spotify
phone
phone__simple_note
phone__simple_note__venmo
phone__splitwise__venmo
phone__venmo
simple_note
simple_note__spotify
spotify
venmo
```

已确认 `todoist` 不在公开 YAML 生成器中，`splitwise` 只出现在 `phone__splitwise__venmo` 组合里，且官方场景偏向“发消息/付款/整理照片”。扩展 pilot 优先使用这些**覆盖不足或未被覆盖**的应用与操作：

- `todoist`：项目/分区/标签/完成状态的组织与批量维护；
- `splitwise`：群组账本结算，而不是官方常见的“发消息给没有账号的人”；
- `file_system`：收件箱整理与索引，避开官方已有的账单汇总、照片整理、文件前缀任务；
- `simple_note`：已有 4 族的标签、备份、条件替换、归档，继续保留但控制占比。

### 2.2 场景质量要求

每个模板族在生成前必须能回答：

1. 这个场景在真实用户生活中是否自然？
2. 它和官方 13 个 YAML 应用组合在“对象、操作、约束”三者中至少两者不同吗？
3. 是否存在明确的错误路径（no-op、部分完成、错对象、多余副作用）？
4. 参考解是否只依赖公开 API，而不是读取私有数据？
5. 指令是否足够具体，使正确解唯一到可验证的状态，而不是靠猜测？

不满足的模板族不进入 pilot。

## 3. 20 族扩展批次设计（9 + 6 + 5）

### 3.1 规模与 split

当前扩展池共 **20 个模板族 / 72 条任务**：4 个既有族各 6 条，16 个新族各 3 条。后续扩到 30 族时再统一每族 6–10 条。

| 难度 | 模板族数 | 实例数 | 说明 |
|---|---:|---:|---|
| easy | 4 | 18 | 单应用、单步或少量重复操作，过滤条件简单 |
| medium | 10 | 36 | 跨对象/跨应用，含条件过滤、时间选择或派生对象 |
| hard | 6 | 18 | 跨应用/精确计算/状态恢复/实体合并 |

难度不是按“操作阶段数”强行凑比例，而是按第 3.4 节的多维度评分给出；5e3a9d2 保持 medium，不为了 3/3/3 人为标 hard。

split 采用族级分配，pilot 内部分为：

| split | 族数 | 用途 |
|---|---:|---|
| train | 6 | 9a、5e、e1、t1、f8、t2；只用于 SFT / 诊断 / 教学（24 条） |
| dev | 7 | 7b 为 ext_dev_val；e2、m1、f3、p3、f4、v1 为 ext_dev_sel（24 条） |
| eval | 7 | h1、h2、p4、s6、s7、q1 为 pilot_eval；4c 为 pilot_transfer_eval（24 条） |

> 这里的 `train/dev/eval` 是扩展池的内部划分，不是官方 split；`eval` 也不是最终论文测试集。最终扩展测试集在 pilot 通过后单独构建并冻结。

### 3.2 族级设计表

| 族 ID | 难度 | split | 应用 | 场景 | 主要能力 |
|---|---|---|---|---|---|
| `9a1c4e2` | easy | train | simple_note | 给所有带来源标签的笔记追加归档标签并取消置顶 | 条件过滤、批量更新、负作用检查 |
| `4c8e2a7` | easy | eval (transfer) | simple_note | 只对“置顶且带来源标签”的笔记替换标签并取消置顶 | 复合条件、unpinned decoy；与 9a1c4e2 同语义族，仅作迁移型 eval |
| `e1a7c3d` | easy | train | todoist | 重命名项目中某个分区的全部未完成任务 | 项目/分区定位、批量标题更新 |
| `7b2d9f1` | medium | dev | simple_note + file_system | 把带标签的笔记备份为文件并取消置顶 | 跨应用读取/写入、精确文件内容 |
| `5e3a9d2` | medium | train | simple_note | 给未置顶笔记追加归档行并创建索引笔记 | 多阶段更新 + 派生对象 |
| `e2f4b8a` | medium | dev | file_system | 把收件箱散落文件按扩展名归档，并生成排序索引 | 目录遍历、移动、派生文件 |
| `m1c9d5e` | medium | dev | todoist | 给项目中带来源标签的未完成任务加新标签并升为高优先级 | 条件过滤、标签创建、批量更新 |
| `h1b6e2f` | hard | eval | todoist + simple_note | 把项目未完成任务导出为 Simple Note 清单，再批量标记完成 | 跨应用、派生笔记、状态更新 |
| `h2d8a4c` | hard | eval | splitwise | 结算群组所有未清余额，使每个成员净余额归零 | 账本理解、净额计算、精确最少支付 |
| `t1a4c7e` | easy | train | todoist | 把项目中逾期未完成任务滚动到今天并升为高优先级 | 时间比较、批量状态更新 |
| `f3b7d2a` | medium | dev | file_system | 按文件名日期把日志归档到年份目录并生成索引 | 时间解析、目录移动、索引 |
| `p3c6e9a` | medium | dev | phone | 解决同一标签下 15 分钟内的闹钟冲突 | 时间聚类、约束判断、状态更新 |
| `p4d8f1c` | hard | eval | phone | 按姓名合并重复联系人并合并关系标签 | 实体关联、冲突合并 |
| `f8c2e5b` | hard | train | file_system | 从中断的归档状态恢复：补齐移动、重建清单、删 staging | 异常恢复、状态一致性 |
| `s6d9a3f` | hard | eval | splitwise | 读取一笔支出并按份额记录 50% 退款 | 数值计算、分摊、支付记录 |
| `t2d5e8a` | medium | train | todoist | 把截止日窗口内未完成任务升为高优先级 | 时间过滤、优先级更新 |
| `f4a7c2d` | medium | dev | file_system | 按文件内容去重并生成删除报告 | 内容比较、集合去重 |
| `s7b3d6e` | hard | eval | splitwise | 清理同付款人/收款人/金额/描述的重复支付 | 实体去重、软删除 |
| `q1c4e7f` | medium | eval | spotify | 合并两个播放列表并删除源播放列表 | 集合合并、去重、删除 |
| `v1e6c3a` | medium | dev | venmo | 拒绝指定发送者且描述含标记的待处理请求 | 条件过滤、请求状态 |

> `5e3a9d2` 保持 difficulty 2/medium：它是多阶段操作，但不含数值计算或全局优化，不能仅凭“阶段多”标 hard。第二批已补入 p4、f8、s6，使 hard 达到 5 族；30 族扩展仍要优先补时间推理、数值约束、异常恢复等 hard 能力，而不是把 medium 族重标为 hard。

### 3.3 每个族的题面与验收要点

#### `e1a7c3d`：Todoist 分区批量重命名（easy）

题面模板：

> In my Todoist project "{project_name}", append "{suffix}" to the title of every incomplete task in the "{section_name}" section. Do not modify completed tasks, tasks in other sections, or tasks in other projects.

验收：

- 只有 `todoist.Task` 变化；
- 被更新的任务 id 集合恰好等于该分区未完成任务集合；
- 每个目标标题精确等于原标题 + suffix；
- 同分区已完成任务、其他分区、其他项目均不变；
- 目标项目不带协作者，避免通知副作用污染状态检查。

#### `e2f4b8a`：File System 收件箱归档与索引（medium）

题面模板：

> Organize the loose files directly inside "{inbox_directory}" in my file system: move each file into a subdirectory named after its lowercase extension without the dot (e.g., "report.txt" -> "txt/report.txt"), and create "{index_path}" listing the moved files as "<extension>/<filename>", one per line, sorted alphabetically. Leave files already in subdirectories unchanged and do not change any file contents.

验收：

- 原文件被移动为精确目标路径，内容逐字节保持；
- `index.txt` 内容与排序精确匹配；
- 子目录中的已有文件保持不变；
- 收件箱外文件不发生变化；
- 不允许额外文件、遗漏文件或改内容。

#### `m1c9d5e`：Todoist 条件标签与优先级（medium）

题面模板：

> In my Todoist project "{project_name}", for every incomplete task that has the label "{source_label}", add the label "{new_label}" and set its priority to high. Do not modify other tasks.

验收：

- 只修改项目内“未完成且带 source_label”的任务；
- 目标任务的 priority 变为 high，新增 new_label；
- 已完成任务即使带 source_label 也不变；
- 项目外带 source_label 的任务不变；
- 新标签恰好创建一次且只链接到目标；目标原有标签全部保留；
- 项目内非目标任务的标签集合逐任务保持不变。

#### `h1b6e2f`：Todoist → Simple Note 清单导出（hard）

题面模板：

> In my Todoist project "{project_name}", create a Simple Note titled "{note_title}" whose content is a markdown checklist with one line per incomplete task in the format "- [ ] <task_title>", sorted by title. Then mark exactly those tasks as completed. Do not modify other notes or tasks in other projects.

验收：

- 新建笔记恰好一个，标题与内容逐行精确匹配，包含全部且仅包含未完成任务；
- 目标未完成任务全部 `is_completed=True`；
- 已完成任务保持已完成，且不被改写；
- 不产生其他笔记或任务变更；
- 跨应用状态检查。

> 原设计曾计划导出到 file_system，但 todoist + file_system 同时加载在登录节点上会触发进程被杀；改用 simple_note 后仍保留跨应用与“派生对象 + 状态更新”的难度，且生成和验证稳定。

#### `h2d8a4c`：Splitwise 群组结算（hard）

题面模板：

> Settle all outstanding balances in my Splitwise group "{group_name}" using the minimum possible number of payments so that every member's net balance becomes zero. Use "{payment_description}" as the payment description. Do not add, edit, or delete expenses.

验收：

- 只新增 `splitwise.Payment`（以及 record_payment 自然产生的通知）；
- Verifier 从**未修改的起始账本**独立重算零和子集划分，得到精确最少支付数，并要求实际支付数严格等于该值；不是“≤ 非零成员数 − 1”的弱上界；
- 每条支付在同一群组、描述精确、金额为正、付款人与收款人不同；
- 所有成员最终净余额为 0（按分检查，允许 ±0.02 的显示/汇总舍入误差）；
- 不新增/删除/修改 expense、group 或其他账本对象。

### 3.4 难度评分与语义族审计

难度不再用“应用数、API 数、阶段数”直接决定，而用 8 个 0–2 分维度（总和 0–16）：

| 维度 | 含义 |
|---|---|
| information_acquisition | 需要从几个对象/页面/应用获取信息 |
| conditional_complexity | 条件数量、合取/析取和边界 |
| planning_depth | 是否需要先规划再执行、是否存在阶段依赖 |
| computational_reasoning | 是否需要数值计算、约束求解或精确优化 |
| tool_dependency | 是否需要跨应用/多 API 协同 |
| state_management | 是否需要生成派生状态并保持多处一致 |
| distractor_density | 干扰对象、已完成对象、同标签对象的数量 |
| recovery_burden | 出错后是否需要回滚、重试或异常恢复 |

band：easy 0–7，medium 8–11，hard 12–16。逐族分数与标签在：

```text
extension/appworld-dev/manifests/family_metadata.json
extension/appworld-dev/manifests/semantic_family_audit.json
```

当前分布是**设计时 rubric**；已完成第一轮 Qwen3-4B/教师小规模 smoke（见 `document/appworld_ext_calibration.md`），但样本小、无置信区间，不能用它替代完整校准或据此重标难度。

| 族 | 分数 | 标签 | 语义族 | 评估角色 |
|---|---:|---|---|---|
| 9a1c4e2 | 6 | easy | simple_note_tag_edit | ext_train |
| 4c8e2a7 | 7 | easy | simple_note_tag_edit | pilot_transfer_eval |
| e1a7c3d | 5 | easy | todoist_section_edit | ext_train |
| 7b2d9f1 | 9 | medium | simple_note_cross_app_backup | ext_dev_val |
| 5e3a9d2 | 9 | medium | simple_note_archive_index | ext_train |
| e2f4b8a | 9 | medium | file_system_inbox_index | ext_dev_sel |
| m1c9d5e | 9 | medium | todoist_conditional_label | ext_dev_sel |
| h1b6e2f | 12 | hard | todoist_note_export | pilot_eval |
| h2d8a4c | 12 | hard | splitwise_optimal_settlement | pilot_eval |
| t1a4c7e | 7 | easy | todoist_overdue_rollover | ext_train |
| f3b7d2a | 9 | medium | file_system_dated_archive | ext_dev_sel |
| p3c6e9a | 11 | medium | phone_alarm_conflict | ext_dev_sel |
| p4d8f1c | 12 | hard | phone_contact_merge | pilot_eval |
| f8c2e5b | 13 | hard | file_system_recovery | ext_train |
| s6d9a3f | 12 | hard | splitwise_refund | pilot_eval |
| t2d5e8a | 11 | medium | todoist_priority_triage | ext_train |
| f4a7c2d | 11 | medium | file_system_content_dedupe | ext_dev_sel |
| s7b3d6e | 13 | hard | splitwise_payment_dedupe | pilot_eval |
| q1c4e7f | 11 | medium | spotify_playlist_merge | pilot_eval |
| v1e6c3a | 8 | medium | venmo_request_deny | ext_dev_sel |

关键结论：

- `9a1c4e2` 与 `4c8e2a7` 属于同一语义族 `simple_note_tag_edit`。4c 保留在 eval 但标记为 `pilot_transfer_eval`，**只用于迁移型诊断，不作为未见场景泛化证据**；所有 pilot 族的 `final_eligible` 均为 false，最终 final 必须用新族。
- 5e3a9d2 标为 medium，不再因多阶段而强行标 hard；第二批补入 p4、f8、s6 后，hard 达到 5 族，覆盖实体合并、恢复和数值退款。
- `evaluation_role` 明确区分 ext_train、ext_dev_val、ext_dev_sel、pilot_eval、pilot_transfer_eval；语义族、split、最终资格由 `scripts/audit_semantic_families.py` 检查。

官方覆盖口径修正：

- 官方公开的 13 个 `.yaml` 是**应用组合文件**，不是 13 个 generator class；
- 当前 repo 注册的官方 generator class 为 52 个（不含 9 个自定义族），覆盖 14 个应用组合（含 `wallet`）；
- 因此不能把“13 个 YAML 文件”直接写成“13 个模板族”，也不能用 52 个类反推公开任务数；扩展对照以 13 个公开 YAML 组合和实际注册类为准，两者分别披露。

### 3.5 既有 4 族的完整复核材料

#### 9a1c4e2（easy，train）

- 题面：`For every Simple Note tagged "{source_tag}", add the tag "{new_tag}" and unpin it. Do not modify any other note.`
- 参考解：`search_notes` → `show_note` → `update_note(tags=原标签+new_tag,pinned=False)`；只调用 Simple Note 公共 API。
- Verifier：只允许 `simple_note.Note` 变化；不增删笔记；更新 id 集合等于目标；tags 精确、pinned=false，除 `updated_at` 外无其他字段变化。
- 负例：no-op、部分目标、错 tag、仍置顶、改其他笔记；合法替代解（逆序更新）接受。
- 证据：`repo/generate/tasks/task_generators/msh_dev_simple_note.py`、`logs/negative_verifier_full_db.log`。

#### 7b2d9f1（medium，dev_val）

- 题面：`For every Simple Note tagged "{source_tag}", save a backup at "{backup_directory}<note_id>.txt" with its title on the first line and content on the following lines, then unpin the note. Do not modify any other note or file.`
- 参考解：Simple Note 查询 → File System `create_directory` + `create_file` → `update_note(pinned=False)`；跨应用公共 API。
- Verifier：只允许 File/Directory/Note 变化；新增文件路径与内容精确；目标笔记 unpin 且其余字段不变；无额外文件/笔记。
- 负例：no-op、缺文件、错内容、多文件、未取消置顶、改其他笔记；合法替代解（不同创建顺序）接受。
- 证据：`msh_dev_note_backup.py`、`logs/negative_verifier_cross_app_final.log`。

#### 4c8e2a7（easy，pilot_transfer_eval）

- 题面：`For every pinned Simple Note tagged "{source_tag}", replace that tag with "{new_tag}" and unpin it. Do not modify unpinned quote notes or any other note.`
- 参考解：`search_notes` → 过滤 `pinned` → `update_note` 仅替换 source tag 并 unpin。
- Verifier：只允许 Note 变化；不增删；更新 id 等于 pinned 目标；unpinned 同 tag 笔记是 decoy；tags/pinned 精确，其他字段不变。
- 负例：no-op、部分目标、错 tag、仍置顶、改 unpinned decoy、改其他笔记；合法替代解接受。
- 语义注意：与 9a1c4e2 同属 `simple_note_tag_edit`，因此只作迁移型 eval，`final_eligible=false`，不能当作未见场景。
- 证据：`msh_dev_quote_archive.py`、`logs/negative_verifier_quote_archive.log`。

#### 5e3a9d2（medium，train）

- 题面：`For every unpinned Simple Note tagged "{source_tag}", append "Archived: {archive_date}" and create a new note titled "{archive_title}" listing their titles. Do not modify pinned quote notes or any other note.`
- 参考解：筛选 unpinned 目标 → `add_content_to_note(append)` → `create_note` 索引；只调用 Simple Note API。
- Verifier：只允许 Note 变化；新增索引恰好一个；目标内容精确并以归档行结尾；pinned 目标/其他笔记不变；无多余笔记。
- 负例：no-op、缺索引、错索引、缺目标更新、错归档行、改其他笔记；合法替代解接受。
- 难度：多阶段 + 派生对象，但无计算/全局优化，rubric 总分 9 → medium，不强行标 hard。
- 证据：`msh_dev_note_archive.py`、`logs/negative_verifier_note_archive_final3.log`。

#### 新增 11 族的对应材料

| 族 | 生成器 | 负例日志 | 合法替代解 |
|---|---|---|---|
| e1a7c3d | `msh_dev_todoist_rename.py` | `logs/negative_verifier_todoist_rename.log` | 逆序重命名接受 |
| e2f4b8a | `msh_dev_file_inbox.py` | `logs/negative_verifier_file_inbox.log` | 逆序移动/建索引接受 |
| m1c9d5e | `msh_dev_todoist_focus.py` | `logs/negative_verifier_todoist_focus.log` | 逆序加标签/改优先级接受 |
| h1b6e2f | `msh_dev_todoist_export.py` | `logs/negative_verifier_todoist_export.log` | 逆序完成任务接受 |
| h2d8a4c | `msh_dev_splitwise_settle.py` | `logs/negative_verifier_splitwise_settle.log` | 另一最优划分/顺序接受 |
| t1a4c7e | `msh_dev_todoist_overdue.py` | `logs/negative_verifier_todoist_overdue.log` | 逆序更新接受 |
| f3b7d2a | `msh_dev_file_dated_archive.py` | `logs/negative_verifier_file_dated_archive.log` | 逆序移动/建索引接受 |
| p3c6e9a | `msh_dev_phone_alarm_conflict.py` | `logs/negative_verifier_phone_alarm_conflict.log` | 逆序禁用接受 |
| p4d8f1c | `msh_dev_phone_contact_merge.py` | `logs/negative_verifier_phone_contact_merge.log` | 逆序合并且并集一致接受 |
| f8c2e5b | `msh_dev_file_recovery.py` | `logs/negative_verifier_file_recovery.log` | 逆序移动且清单一致接受 |
| s6d9a3f | `msh_dev_splitwise_refund.py` | `logs/negative_verifier_splitwise_refund.log` | 逆序支付接受 |


### 3.6 第二批 6 族（2026-12-17）

| 族 | 题面要点 | 参考解 API | Verifier 关键点 | 负例 |
|---|---|---|---|---|
| `t1a4c7e` | 项目内逾期未完成任务改到今天并升高优先级 | `create_task`/`show_tasks`/`update_task` | 只改目标 id；due_date/priority 精确；未来任务不变 | no-op、部分、错日期、多改、额外字段 |
| `f3b7d2a` | 日期命名文件移入年份目录并建索引 | `show_directory`/`move_file`/`create_file` | 目标路径/内容/索引精确；非匹配与嵌套文件不变 | no-op、部分、错索引、改内容、多文件 |
| `p3c6e9a` | 同标签 15 分钟内闹钟只保留最早 | `show_alarms`/`update_alarm` | 只禁用目标；最早/孤立闹钟保持 enabled；其他字段不变 | no-op、部分、错簇、多禁、改字段 |
| `p4d8f1c` | 同名且带 `msh-merge` 的联系人合并 | `search_contacts`/`update_contact`/`delete_contact` | 保留最小 id；关系并集精确；重复删除；decoy 不变 | no-op、部分、错并集、多删、改字段 |
| `f8c2e5b` | 从中断归档恢复：移动、重建清单、删 staging | `show_directory`/`move_file`/`create_file`/`delete_directory` | 移动集合/内容/清单精确；已归档文件保留；staging 消失 | no-op、部分、错清单、staging 残留、多文件 |
| `s6d9a3f` | 找到指定支出并记录 50% 退款 | `show_groups`/`show_group_expenses`/`record_payment` | Payment 集合（收款人/金额/描述）精确；expense/group 不变 | no-op、部分、错金额、错描述、多支付 |

这 6 族都已重新生成 3 条；2026-12-17 的 15 族审计为 `errors=[]`。新族**尚未**进入学生/教师校准（当前校准只覆盖前 9 族），不能把 9 族校准结果外推到 15 族。

### 3.7 第三批 5 族（20 族中间批次）

| 族 | 题面要点 | 参考解 API | Verifier 关键点 | 负例 |
|---|---|---|---|---|
| `t2d5e8a` | 截止日窗口内未完成任务升为高优先级 | `show_tasks`/`update_task` | 只改目标 priority；due date/其他任务不变 | no-op、部分、错优先级、多改、改标题 |
| `f4a7c2d` | 按内容去重并生成报告 | `show_directory`/`show_file`/`delete_file`/`create_file` | 保留最小文件名；删除集合/报告精确；唯一文件保留 | no-op、部分、错误保留、多删、错报告 |
| `s7b3d6e` | 清理重复 Splitwise 支付 | `show_group_payments`/`delete_payment` | 只标记重复项 deleted；最早支付/decoy 保留 | no-op、部分、删最早、删 decoy、改金额 |
| `q1c4e7f` | 合并 Spotify 播放列表 | `show_playlist_library`/`show_playlist`/`add_song_to_playlist`/`delete_playlist` | 目标歌单并集精确；源删除；decoy 不变 | no-op、部分、保留源、加重复/错误歌、改 decoy |
| `v1e6c3a` | 拒绝指定发送者的待处理 Venmo 请求 | `show_received_payment_requests`/`deny_payment_request` | 只拒绝目标；denied_at 精确；decoy 保持 pending | no-op、部分、误拒 decoy、误批准、改金额 |

这一批将总规模推进到 **20 族 / 72 条**；仍不是 30 族 final。新族未进入学生校准前，不继续扩到 30。

## 4. 生成与质量门槛

### 4.1 每族的生成流程

1. 在 `extension/appworld-dev/repo/generate/tasks/task_generators/` 新增生成器；
2. 生成 3 条实例，参考解执行成功；
3. verifier 在参考解上通过；
4. no-op 至少失败一个强测试（不允许空操作即通过）；
5. 构造至少 5 个负例：no-op、部分完成、错对象、错值、多余副作用；
6. 构造至少 1 个合法替代解，必须被接受；
7. 记录生成日志、测试数、no-op 通过数、负例结果；
8. 通过族级 split 审计与 generator 审计。

### 4.2 质量门槛

- 参考解通过：必须；
- 所有负例被拒绝：必须；
- 合法替代解被接受：必须；
- no-op 通过数 < 总测试数：必须；
- 每族至少 3 条实例：必须；
- 实例之间不能只有数字/用户名不同，必须有对象或条件变化；
- 题面、public/private data、solution、evaluation 四者一致；
- 任务指令不暴露私有答案（如目标 id 列表）；
- 索引/清单类文件比较忽略末尾多余换行，避免把合法写法误判为错误；
- 不能依赖官方 test 的 task id、数据或分数。

## 5. 后续：15 → 30 族扩展

pilot 通过后按以下顺序扩展：

1. 保持 9 族的难度比例，新增 7 个 easy、7 个 medium、7 个 hard，共 30 族；
2. 每族先做 3 条 pilot，质量通过后按 split 扩到 6–10 条；
3. 新增族优先补足 pilot 未覆盖的应用/操作：
   - `todoist`：项目模板、任务依赖、评论/附件；
   - `splitwise`：非群组账本、部分结算、货币/舍入；
   - `file_system`：压缩包、目录树、文件元数据；
   - `phone` / `simple_note` / `spotify` 的交叉组合，但避开官方已有场景；
4. 最终扩展集独立冻结：
   - 从 30 族中划出 train/dev/eval/final 四部分；
   - final 只在方法锁定后生成或解锁；
   - final 不与 pilot eval 混用，不参与任何调参；
   - 论文报告时明确区分官方 test、扩展 eval、扩展 final。

### 5.1 目标规模

| 部分 | 族数 | 每族实例 | 任务数 | 用途 |
|---|---:|---:|---:|---|
| 扩展 train | 12 | 6–10 | 72–120 | SFT、诊断、教学 |
| 扩展 dev | 8 | 6–10 | 48–80 | 教学 G、组件接受 |
| 扩展 eval | 6 | 6–10 | 36–60 | 开发留出 |
| 扩展 final | 4 | 6–10 | 24–40 | 方法锁定后一次性报告 |

总数目标约 180–300 条，具体按质量门槛调整；宁少勿滥。

### 5.2 30 族能力覆盖矩阵（设计约束，尚未生成）

从现有 20 族继续补 10 族到 30；候选池给出 21 个备选，按能力覆盖和 API 可行性筛选 10 个。不能靠替换应用名或对象名凑数。每个候选族先填下表，再检查原生 API 是否支持、是否能构造 no-op/部分完成/非最优/合法替代解。

| 能力 | pilot 现状 | 30 族目标 | 候选场景（需 API 核实） |
|---|---|---|---|
| 时间推理 | 弱 | ≥3 族 | 跨时区/截止日/重复日程/账期切分 |
| 数值计算 | h2 强 | ≥3 族 | 分摊、折扣、分期、预算约束、汇率 |
| 实体关联 | 中 | ≥4 族 | 联系人-订单-账本-文件的多跳关联 |
| 跨应用一致性 | h1/7b | ≥5 族 | todoist+note+file、splitwise+venmo、phone+note |
| 全局约束优化 | h2 | ≥2 族 | 最少操作、容量/预算/优先级约束 |
| 动态条件分支 | m1/4c | ≥4 族 | 依状态变化的规则、条件嵌套 |
| 异常恢复 | 无 | ≥2 族 | 失败重试、部分成功回滚、冲突合并 |
| 多阶段依赖规划 | 5e/h1 | ≥4 族 | 先派生再更新、先校验再提交 |

扩展节奏按 **9 → 15 → 30**：先在 9 族上完成质量复核和学生/教师难度校准，再补 6 族（优先 hard 与异常恢复），最后补 15 族并冻结 final。每一批都要重新跑语义族、split、generator 和负例审计。

### 5.3 30 族候选池（20 个现有 + 21 个候选，选择 10 个；均未生成）

| # | 候选场景 | 应用 | 主要能力 | 状态 |
|---:|---|---|---|---|
| 1 | 截止日滚动后重排项目任务 | todoist | 时间推理、状态更新 | 待 API 核实 |
| 2 | 按账期切分群组支出并重算余额 | splitwise | 时间推理、数值计算 | 待 API 核实 |
| 3 | 解析账单文件并按供应商汇总 | file_system | 数值计算、信息抽取 | 待 API 核实 |
| 4 | 预算笔记与实际支出对账 | simple_note + splitwise | 跨应用一致性、数值 | 待 API 核实 |
| 5 | 任务依赖链重排与阻塞解除 | todoist | 规划深度、全局约束 | 待 API 核实 |
| 6 | 联系人重复合并与活动记录保留 | phone | 实体关联、冲突合并 | 待 API 核实 |
| 7 | 项目回顾笔记生成并回写任务 | todoist + simple_note | 跨应用、派生对象 | 待 API 核实 |
| 8 | 分摊付款与群组支付一致性检查 | splitwise + venmo | 跨应用一致性、数值 | 待 API 核实 |
| 9 | 文件附件清单与任务附件对齐 | file_system + todoist | 跨应用、实体关联 | 待 API 核实 |
| 10 | 播放列表重复曲目合并 | spotify | 实体关联、集合去重 | 待 API 核实 |
| 11 | 标签层级清理与冲突消解 | todoist | 全局约束、状态管理 | 待 API 核实 |
| 12 | 受限条件下的最少结算 | splitwise | 全局优化、数值 | 待 API 核实 |
| 13 | 归档失败后的回滚与重试 | file_system | 异常恢复、状态管理 | 待 API 核实 |
| 14 | 批量任务部分失败后的补偿 | todoist | 异常恢复、幂等 | 待 API 核实 |
| 15 | 闹钟冲突检测与最小时刻调整 | phone | 时间推理、约束 | 待 API 核实 |
| 16 | 重复笔记合并并保留链接 | simple_note | 实体关联、冲突合并 | 待 API 核实 |
| 17 | 日志按月轮转与索引重建 | file_system | 时间推理、派生文件 | 待 API 核实 |
| 18 | 周期性任务实例生成 | todoist | 时间推理、规划 | 待 API 核实 |
| 19 | 账本退款与部分结算 | splitwise | 数值、状态一致性 | 待 API 核实 |
| 20 | 联系人-账单-任务三跳对账 | phone + splitwise + todoist | 多跳实体关联 | 待 API 核实 |
| 21 | 多应用归档计划与失败恢复 | todoist + simple_note + file_system | 多阶段规划、恢复 | 待 API 核实 |

每个候选必须先做 API 可行性验证、参考解、verifier、5 个以上负例和 1 个合法替代解；未通过前不进入 30 族正式池。不能通过“换应用名/换对象名”把同一程序结构重复计数。

## 6. 论文披露字段

最终论文/附录至少披露：

- 生成器 ID、应用组合、难度、split；
- 题面模板与实例化参数；
- public/private data 的字段含义（不泄露私有答案）；
- verifier 的测试项与 negative cases；
- 参考解使用的 API 列表；
- 生成时的 AppWorld 版本、data 版本、base DB 版本、随机种子；
- 族级 split 审计结果；
- 与官方 13 个 YAML 应用组合的场景差异说明；
- 最终扩展集与官方 test 的隔离声明。

## 7. 当前进度

- [x] 完成第一批 9 族（39 条）；
- [x] 完成第二批 6 族（18 条）；
- [x] 完成第三批 5 族（15 条）：`t2d5e8a`、`f4a7c2d`、`s7b3d6e`、`q1c4e7f`、`v1e6c3a`；
- [x] 20 族共 72 条；参考解、no-op、负例、替代解、split、generator、语义/难度、参考解 API 审计通过；
- [ ] 20 族学生/教师校准（前 9 族已 smoke，后 11 族未覆盖）；
- [ ] 继续 20 → 30；
- [ ] 冻结最终扩展 final。

### 7.1 当前审计结果（2026-12-17）

| 项 | 结果 |
|---|---|
| 自定义任务总数 | 72（4 族 × 6 + 16 族 × 3） |
| 全部参考解 | 通过 |
| 全部任务 `validation_passed` | true |
| 每族 negative cases | 5–6 个全部被拒绝 |
| 每族合法替代解 | 全部被接受 |
| no-op | 均未通过全部测试 |
| 族级 split 审计 | `errors=[]` |
| generator 审计 | `errors=[]` |
| 语义族/难度审计 | `errors=[]`；4c 为显式 transfer eval |
| 参考解 API 审计 | 72/72 无私有 DB/隐藏答案/直接 IO |

审计产物：

```text
extension/appworld-dev/manifests/b2_task_manifest.json
extension/appworld-dev/manifests/b2_split_manifest.json
extension/appworld-dev/manifests/custom_generator_audit.json
extension/appworld-dev/manifests/family_metadata.json
extension/appworld-dev/manifests/semantic_family_audit.json
extension/appworld-dev/manifests/reference_solution_audit.json
extension/appworld-dev/logs/ext20_split_audit_final.log
extension/appworld-dev/logs/ext20_generator_audit_final.log
extension/appworld-dev/logs/ext20_semantic_audit_final.log
extension/appworld-dev/logs/ext20_reference_audit_final.log
```

### 7.2 难度校准 smoke 与后续协议

已完成第一轮小规模校准 smoke：学生 Qwen3-4B 27 条（3 条/族），教师 DeepSeek-V4.1-Flash 9 条（1 条/族）。结果与限制见 `document/appworld_ext_calibration.md`。

- 学生：5/27 = 18.5%；easy 3/9、medium 2/12、hard 0/6。
- 教师：7/9 = 77.8%；5e 首次失败后 trace 重跑成功，h2 在 25 步内未完成。
- 方向与 rubric 一致，但样本小、无置信区间；不据此改 difficulty_label。

后续完整校准按以下顺序做，避免无谓 GPU 开销：

1. **CPU/数据检查**：9 族 × 3 条，检查参考解、no-op、负例、合法替代解；已完成。
2. **小规模学生 smoke**：Qwen3-4B-Instruct-2507，先在 1 个 easy 族 × 1 条上跑通 rollout 和 verifier；再扩到 9 族 × 1 条；最后 9 族 × 3 条 × 2 个 seed。
3. **教师/强模型对照**：同一组任务，记录 TGC/SGC、步数、失败类型（定位失败/动作错误/状态副作用/提前终止）。
4. **重标难度**：只有学生/教师表现与 rubric 明显冲突时才改标签；改标签必须同步 `family_metadata.json`、task metadata 和本文档。
5. **不进入正式结论**：校准 rollout 只用于难度和任务质量，不作为 MSH 有效性证据；官方 test 仍冻结。

## 8. 第二轮审查修订记录（2026-12-17）

| 审查问题 | 处理 | 证据 |
|---|---|---|
| H2 只验证“≤ 非零成员数 − 1”，不是最优 | Verifier 从起始账本独立做零和子集划分 DP，要求支付数严格等于精确最优；参考解也改为精确最优划分；负例包含余额仍为零但多付的冗余环 | `msh_dev_splitwise_settle.py`、`negative_verifier_splitwise_settle.log` |
| E1 题面与目标集合对已完成任务的语义不一致 | 题面改为“未完成任务”；setup 只把未完成任务放入 targets，已完成任务作为 decoy；solution 加 `is_completed=False` | `msh_dev_todoist_rename.py`、`e1a7c3d_*` |
| M1 标签复用/非目标任务标签关系未检查 | 新增目标原标签保留、目标标签集合精确、项目内非目标任务标签集合逐任务不变 | `msh_dev_todoist_focus.py`、`negative_verifier_todoist_focus.log` |
| 9a/4c 程序结构相似但跨 train/eval | 标为同一 `simple_note_tag_edit` 语义族；4c 改为 `pilot_transfer_eval`，`final_eligible=false`；语义审计给出 warning | `family_metadata.json`、`semantic_family_audit.json` |
| 5e 不应因多阶段直接算 hard | 回到 difficulty 2/medium；hard 仅保留 h1/h2；30 族优先补 hard | `family_metadata.json`、`b2_task_manifest.json` |
| 原有 4 族材料不完整 | 在 §3.5 补齐题面、参考解 API、verifier、负例、合法替代解与日志 | `document/appworld_ext.md` §3.5 |
| 官方 13 个应用组合 vs 模板族统计错误 | 改为“13 个公开 YAML 应用组合文件；52 个注册 official class；14 个应用组合” | §1.1、§3.4、`semantic_family_audit.json` |
| 难度只按阶段/应用数 | 新增 8 维 0–2 分 rubric 与 band；明确 rubric 不是模型校准 | §3.4、`family_metadata.json` |
| split 职责不清 | 明确 ext_train、ext_dev_val、ext_dev_sel、pilot_eval、pilot_transfer_eval；pilot 族均不可进 final | §3.1、§3.4 |
| 30 族不要一次性批量扩展 | 增加 9→15→30 节奏、能力覆盖矩阵、21 个候选池；均标“待 API 核实/未生成” | §5.2、§5.3 |
| 参考解可能使用私有数据库/隐藏答案 | 新增静态 API 审计：禁止 `models.`、`private_data`、`ground_truth`、直接 IO；39/39 通过 | `scripts/audit_reference_solutions.py`、`manifests/reference_solution_audit.json` |

尚未完成、不能声称已完成的项：

- 完整难度校准（每族 3 条 × 2 seed 学生，教师每族 3 条）尚未完成；已完成 27 条学生 + 9 条教师 smoke，见 `appworld_ext_calibration.md`；
- 决定性状态重放、分级帮助搜索、干净修复率统计；
- 30 族候选的 API 可行性、参考解、verifier 和负例。

这些必须在 9 族修订数据锁定后，按 GPU/教师预算先 smoke 再放大执行。
