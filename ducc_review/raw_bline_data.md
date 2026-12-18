<!-- subagent raw, 2026-12-18T02:52:46.426Z -->

已完成只读审阅（未写入任何文件）。以下结论全部基于实际读到的代码与 manifest。

---

# 一、高危问题清单

## P0-1 审计脚本对"题面"不自证：YAML/文档字符串与运行时题面已经不一致，但 audit 仍报 `errors=[]`

- **位置**：`scripts/audit_custom_generators.py:88`
  ```python
  if normalize(klass.__doc__ or "") != normalize(entry["instruction_template"]):
  ```
  只比较 **class docstring** 与 **YAML 的 instruction_template**，从不读 `data.instruction_template`（运行时真正写进 `specs.json` 的题面），也不读生成出来的 task。
- **实测**：30 族里 docstring 与 YAML 全部一致（所以该检查恒通过），但有 **3 族的 YAML/docstring 与运行时题面不同**：
  | 族 | YAML / docstring | 运行时（真实题面） |
  |---|---|---|
  | `t3e8b5a` | "…overdue as of {today} **in every project**…"（`configs/custom_generators.yaml:301`、`custom_generators/msh_dev_todoist_multiproject_overdue.py:13`） | "In my Todoist projects "{project_name_1}" and "{project_name_2}"…"（同文件 `:103-108`） |
  | `5e3a9d2` | "…listing their titles."（`configs/custom_generators.yaml:48`、`msh_dev_note_archive.py:14`） | "…listing their titles **sorted alphabetically, one per line**."（`:81-87`） |
  | `s6d9a3f` | "…half of their share."（`configs/custom_generators.yaml:169`、`msh_dev_splitwise_refund.py:14`） | "…half of their share, **rounded to the nearest cent**."（`:94-100`） |
- **影响**：这 3 条正是 GPT 审查后"已修"的题面澄清。`manifests/custom_generator_audit.json` 对三族均 `issues: []`，`document/appworld_ext.md`（自称"论文披露依据"）引用的也是 YAML 里的旧题面。审计通过 ≠ 题面正确。
- **改法**：`audit_custom_generators.py` 增加一步——对每族读 `root/data/tasks/<gid>_1/specs.json` 的 `instruction`，把 YAML 模板按 `public_data` 渲染后与实际 instruction 归一化比对；不一致即 error。最低限度也要断言 `data.instruction_template` 与 class docstring 相同。

## P0-2 唯一的 eval 族与某个 train 族同语义、同 API，审计用 `transfer_ok` 把泄漏降级成 warning；且 eval 已被模型看过

- **位置**：`scripts/audit_semantic_families.py:118-126`（`allowed = any(transfer for ...)` → 只进 `warnings`）。
- **证据**：
  - `manifests/semantic_family_audit.json`：`4c8e2a7`(eval) 与 `9a1c4e2`(train) 同为 `simple_note_tag_edit`；warnings 里明确写着这条跨 split。
  - `manifests/b2_diversity_audit.json`：`4c8e2a7 <-> 9a1c4e2` 的 `required_apis` **Jaccard = 1.0**（同样 3 个 API：`search_notes/show_note/update_note`），`same_split: false`，靠 `transfer_pair: true` 豁免。
  - 代码层面：`msh_dev_quote_archive.py` 就是 `msh_dev_simple_note.py` 加一个 `pinned` 过滤、把"加标签"换成"换标签"，verifier 结构逐行同构。
  - `manifests/b2_exposure_ledger.json`：`4c8e2a7` 的 `exposures: ["calibration_smoke"]` —— eval 族已经被学生和教师各跑过。
- **影响**：扩展池目前**没有任何未见留出集**。eval 的 6 条只能做迁移诊断（文档已诚实标注），但"eval 上从 X 提升到 Y"这类陈述不能出现在论文里。
- **改法**：二选一并写死：(a) 把 eval 换成与所有 train/dev 族 `semantic_family` 都不同、且 API 集合 Jaccard < 0.5 的新族，并在 `audit_semantic_families.py` 里删掉 `transfer_ok` 豁免分支；(b) 明确声明扩展池只有 train/dev，不做留出评测，所有泛化结论只用官方 test + 未来 final。

## P0-3 语义隔离只查手写的 `semantic_family` 字符串，漏掉跨 split 的结构性克隆

- **位置**：`scripts/audit_semantic_families.py:113-117`（按手写字符串分组）。
- **实测克隆**：
  - `v1e6c3a`(dev, venmo deny) vs `v2f7a2d`(train, venmo approve)：diff 之后只差动作名与金额/描述字面量，setup 结构、过滤条件、2 目标 + 1 decoy、verifier 形状全部相同；两者 `semantic_family` 字符串不同（`venmo_request_deny` / `venmo_request_approval`），因此**跨 split 未被告警**。
  - `s7b3d6e`(dev) vs `s9c2f7d`(dev)：同一算法换成 Expense/Payment，金额/描述硬编码，verifier 逐条同构。
  - `t1a4c7e` / `t2d5e8a` / `t3e8b5a`：三者 `required_apis` Jaccard = 1.0（`b2_diversity_audit.json`），全在 train。
- **影响**：30 族实际可辨识技能约 20–22 个；train/dev 之间的"隔离"被高估，dev 上的选择结果会通过克隆族回灌到 train 能力上。
- **改法**：`audit_semantic_families.py` 增加结构相似度检查——对 `setup/evaluation` 源码做 AST 归一化（去字面量、去变量名）后算 token Jaccard，或用"solution 的 API 调用序列 + private_data 键集合"做相似度；跨 split 且 > 0.8 即 error。

## P0-4 实例级"多样性"是随机四位数制造的，`instruction_unique=167/180` 不能作为证据

- **实测**：把 instruction 里的数字归一化后，**18/30 族的 6 条题面完全相同**（`5e3a9d2, 7b2d9f1, 9a1c4e2, e2f4b8a, f3b7d2a, f4a7c2d, f5c8a3d, f6d9b4e, f8c2e5b, h1b6e2f, p4d8f1c, q1c4e7f, q2b7e4c, t1a4c7e, t2d5e8a, t3e8b5a, t5a2c7e, v2f7a2d`）。这些族的生成器把文件名、内容、金额、日期、目标数量全部硬编码，唯一变化是 `random.randint(1000, 9999)` 嵌进目录/项目/标签名。
  - 例：`msh_dev_file_dedupe.py:51-58`（6 个文件名 + 内容 + 报告文本全写死）、`msh_dev_phone_contact_merge.py:47-50`（两组联系人姓名/关系/电话写死）、`msh_dev_phone_alarm_conflict.py:48`（5 个闹钟时间写死）、`msh_dev_spotify_merge.py:54-56`（固定取 `Song.all()` 前 5 首）。
- **为什么审计没抓到**：`scripts/audit_b2_diversity.py:76-78` 只算 instruction 字符串唯一性和 `dbs/` 文件 hash 唯一性——两者都被一个随机四位数满足（`initial_state_unique = 180/180` 同理）。
- **改法**：`audit_b2_diversity.py` 增加两个指标并设门槛：(1) 数字归一化后的 instruction 唯一率；(2) 每族 `private_data` 的结构签名（目标数量、decoy 数量、键集合）分布。生成器侧把目标数/decoy 数/金额/日期偏移/文件名改为 `rolling_get` 多值。

## P1-1 `t3e8b5a` 的 hard 标签与实现不符（这直接解释 hard == medium）

- **位置**：`custom_generators/msh_dev_todoist_multiproject_overdue.py:46-96`（setup 只建 2 个项目、每项目 1 个逾期任务，且题面点名这两个项目）；`manifests/family_metadata.json` 仍给它 `scores` 合计 12（hard，planning_depth=2、information_acquisition=2、conditional_complexity=2）。
- **对比**：`t1a4c7e`（easy，7 分）要改 3 个任务的 due_date + priority，单项目；`t3e8b5a`（hard，12 分）只改 2 个任务的 priority，两个项目都被点名。**t3 在每个可测维度上都比 t1 简单**，且 `num_tests=2`、no-op 只失败 2 项。
- **影响**：`appworld_ext_calibration.md` 里 hard 37.5% == medium 37.5% 至少有一部分是标签错误而非样本量问题；`document/appworld_ext.md:87` 声称"难度不是强行凑比例"，但 rubric 在任务被简化后没有重打分。
- **改法**：重打 t3 的 rubric（预期落到 easy/medium），或恢复"全项目搜索 + 池外逾期 decoy"的语义并把范围写进题面；同步 `family_metadata.json`、`b2_task_manifest.json`（`difficulty_score_total`）与 `appworld_ext.md`。

## P1-2 "合法替代解被接受"是同义反复，不构成 verifier 不过严的证据

- 30 个 `evaluation` **没有一个使用 `predicted_answer`**（grep 确认只出现在函数签名里），全部是纯终态谓词。
- 所有 `alternative_valid` 只是把操作顺序反过来（例：`scripts/negative_verifier_todoist_multiproject_overdue.py:43-48`、`negative_verifier_todoist_triage.py:43-48`、`negative_verifier_splitwise_settle.py:179-185`）。
- **影响**：终态谓词对顺序天然不敏感，所以"替代解通过"恒成立，与 verifier 质量无关。`b2_verifier_audit_20261217.md:34` 已承认这一点，但它仍被当作"每族通过"的证据写进 `audit_custom_generators.py:119-120`。
- **改法**：每族补 1 个结构性不同的替代解（先分类再批量执行 vs 边检索边改；用不同 API 组合；不同的中间态），并在文档里写明"顺序无关"是设计后果。

## P1-3 负例只覆盖每族 `_1`（30/180），且是直接改终态而非走 API

- 全部 `scripts/negative_verifier_*.py` 硬编码 `Task.load(task_id="<family>_1")`（30 个脚本，只有 `negative_verifier_check.py` 接受参数）。
- `scripts/negative_common.py:11-45` 直接写模型记录后调 `evaluation`，不经过 API；只有 `alternative_valid` 设置 `supervisor.Task.status="success"`，负例本身不设置。
- **影响**：(a) 无法发现"API 可达但语义错误"的终态；(b) 未覆盖 `_2.._6`，而有 12 个族的实例确实不同（`4c/e1/h2/m1/p3/p6/s6/s7/s8/s9/t4/v1`）；(c) 负例走的不是 `world.evaluate()` 的完整路径。
- **改法**：对有实例差异的 12 族至少跑 `_1` 与 `_4`；加一条端到端负例（脚本化坏 agent 走 `world.execute()` 再 `world.evaluate()`）。

## P1-4 题面未声明却会被判失败的约束（会误拒正确解）

| 位置 | 问题 |
|---|---|
| `msh_dev_todoist_export.py:162-163` | 要求新笔记 `tags == []` 且 `pinned == False`，题面只规定 title 与 content |
| `msh_dev_note_archive.py:149-150` | 同上 |
| `msh_dev_todoist_export.py:161`、`msh_dev_note_archive.py:148` | content 精确相等、**没有** `rstrip("\n")`；而 7b/f5/e2 已按 `b2_verifier_audit_20261217.md:15` 放宽 → 同一类误拒只修了 3 族 |
| `msh_dev_file_recovery.py:85-88` | 清单必须包含预先已归档的 `txt/already.txt`；题面"listing every archived file"有歧义，只列自己归档的 3 个文件会被判失败（学生 f8 失败可能就是这个） |
| `msh_dev_splitwise_refund.py:69,129,175` | 金额用 Python `round(x,2)`（银行家舍入），题面只说 "rounded to the nearest cent"；用 Decimal ROUND_HALF_UP 的解在 `x.xx5` 时失败 |
| `manifests/b2_task_manifest.json`（`s8e1f6a_1`） | 题面把 Python list 字面量渲染进自然语言：`split equally among ['joseharr@gmail.com', 'jefsmith@gmail.com', 'glenn.burton@gmail.com']`（`msh_dev_splitwise_expense_correct.py:74` 传的是 list） |

- **改法**：逐条在题面补约束（推荐，因为这些约束本身合理），或放宽检查；`s8` 改成逗号分隔字符串。

## P1-5 边界条件在数据里根本没有被构造（导致"看起来能过"的假通过）

- `t2d5e8a`（`msh_dev_todoist_triage.py:57-63`）：due 日期是 today/+2/+7/+10/None，cutoff = today+3，**没有 due == cutoff 的任务**，"on or before" 的等号不可测。
- `t3e8b5a`（`:60-96`）：逾期日是 today-1/today-2，**没有 due == today**，"overdue as of today" 的边界不可测。
- `p3c6e9a`（`msh_dev_phone_alarm_conflict.py:48`）：间隔只有 10 分钟，**没有 15/16 分钟端点，也没有跨午夜链**；而 solution 用 `"HH:MM"` 字符串排序（`:93`），跨午夜会排错。审计文档声称"15 分钟窗口闭包/端点/跨午夜已明确"，实际只是题面明确了，数据没测。
- `f6d9b4e`（`msh_dev_file_manifest_rename.py:56-60`）：映射线性、无冲突、无目标已存在，rubric 却给 `planning_depth=2`；审计文档承认"只生成线性 old→new 映射"。
- `f3b7d2a`（`msh_dev_file_dated_archive.py:50-58`）：文件名全是不合规边界外的"干净"样例，没有大写扩展名、非零填充日期、多余后缀。
- **改法**：每族加 1–2 个边界 decoy（日期等号、15/16 分钟、跨午夜、重命名链 a→b→c 与目标已存在、文件名格式边界）。

## P1-6 校准的 "seed" 没有真正控制采样

- `scripts/calibrate_families.py:102-126`（vLLM 请求体）与 `:140-180`（教师请求体）**都没有 `seed` 字段**；`--seed` 只传给 `AppWorld(...)`（`:198`）。
- **影响**：`appworld_ext_calibration.md:49` 计划的"2 个 rollout seed"既不可复现，也不构成配对比较；结果 JSON 里的 `seed` 字段有误导性。
- **改法**：vLLM 请求加 `"seed": args.seed`；教师侧在文档里写明不可复现，只报温度与重复次数。

## P1-7 统计口径把族内 rollout 当独立样本

- `scripts/summarize_calibration_90.py:22-47` 与 `scripts/aggregate_calibration.py:27-44` 只算计数和均值，**没有置信区间、没有族级聚类调整**。
- 180 次 rollout 的有效样本量接近 30 族（6/16/8 族分三档）。用 96 vs 48 的二项比较 medium vs hard 会严重高估显著性。
- **改法**：先按族聚合成功率，再用族级 bootstrap 或混合效应 logistic 报 CI；明确"难度校准只用于排序，不做显著性结论"。

---

# 二、质量与统计功效评估

**verifier 健全性（结论：过松风险低，过严风险中等，边界覆盖不足）**

- 全部 30 族采用同一四段式：`changed_model_names()` 白名单 → added/removed 计数 → 目标 id 集合精确相等 → 关键字段值精确 + `changed_field_names` 白名单。状态层面基本没有空转。
- `scripts/audit_b2_instances.py` 是**真检查**（逐任务 `Task.load` + 用未改动的 start 状态跑 `evaluation`），`n_noop_rejected=180/180` 属实。但 no-op 被拒只是最弱的必要条件，证明不了能挡语义错误；`b2_verifier_audit_20261217.md:27` 的表述容易被误读成 verifier 质量证据。
- 跨 app 族（`7b2d9f1`、`h1b6e2f`）双侧状态都查了；`s7/s9` 的软删除、`p4` 的关系并集、`h2` 的最少支付数都比官方模板更细，`h2` 的 `nonminimal_valid` 负例（`negative_verifier_splitwise_settle.py:168-177`）确实能挡住"合法但非最少"的解。
- 找到的实质"过松"只有：`s8e1f6a` 不检查 expense 的 description / group_id（改名也能过，`msh_dev_splitwise_expense_correct.py:134-165`）。
- 一条恒真的测试：`msh_dev_splitwise_settle.py:288` 的 `test.case(optimum, "==", private_data.min_payments)` 是同一份 DP 的自比（setup / solution / evaluation / 负例脚本共 4 份复制），永远通过，属于测试数虚增；文档说"独立重算"是 overstated。

**任务生成器质量**

- 族间近似克隆 4 组（`s7/s9`、`v1/v2`、`t1/t2/t3`、`9a/4c`），30 族实际约 20–22 个独立技能。
- 实例级：18/30 族是同一题换四位数；12 族有真实差异（用 base DB 真实项目/标签/群组的 `e1/m1/t4/v1/h1/h2/s6/s7/s8/s9`，以及 `p3/p6/4c` 的标签轮换）。
- 参考解与 verifier 的一致性由生成期 `validation_passed` 保证，180/180 为 true；没发现"参考答案与 verifier 不一致"的实例。
- 难度标签：rubric 是设计时自评，hard 8 族中 `t3` 明显不成立；train 的 hard 只有 `h1/f8/s6/t3`（t3 存疑），`h2/p4/s7/s9` 四个 hard 全在 dev。

**split 合理性**

- 族级切分本身正确，`scripts/audit_task_pool.py:102-112` 有真实检查（未映射族、重复 instruction、与官方 train/dev 的 task id 重叠、每族 < 3 条），全部通过。
- 但语义隔离靠手写标签（P0-3），eval 只有 1 族 6 条且与 train 同语义同 API、已被暴露（P0-2）。`b2_split_manifest.json` 自己的 warning "eval split has fewer than 30 tasks; do not treat it as a powered final evaluation" 是对的，但阈值 30 也远不够。
- **final 计划可执行性**：`appworld_ext.md:478-492` 计划"从 30 族之外生成 6 个新族、24+ 条、方法锁定后一次性冻结"。流程上可执行，但风险是新族由同一作者用同一批模板复制，很可能又是 `s7/s9` 式克隆；缺少"新族与现有 30 族结构相似度 < 阈值"的准入检查。24 条在 50% 基线下 95% CI 约 ±20pp，偏小。

**审计脚本是否自证**

| 脚本 | 结论 |
|---|---|
| `audit_b2_instances.py` | 真检查（逐实例跑 evaluation），可信 |
| `audit_task_pool.py` | 真检查，但 split 是硬编码常量（`:24-55`），本质是自证 |
| `audit_reference_solutions.py` | 真静态检查（forbidden token + undeclared API），可信，但与 verifier 质量无关 |
| `audit_semantic_families.py` | 部分空转：rubric 自评校验 + 手写标签分组 + `transfer_ok` 豁免 |
| `audit_custom_generators.py` | **主要空转点**：题面只比 docstring vs YAML（P0-1）；负例日志只查三个子串（`:117-120`），无法发现部分负例通过 |
| `audit_b2_diversity.py` | 指标被随机四位数满足（P0-4） |

- 另外：`root/`、`repo/`、`logs/` 都**不在这个 GitHub 副本里**，`manifests/*.json` 里的绝对路径指向 `/seu_nvme/home/yaoli/...`。在本仓库重跑 `audit_custom_generators.py` 会把 30 族全判为 "negative log not clean"。

---

# 三、次要问题

1. `p6b3d8f`：生成器 `difficulty: int = 2`（`msh_dev_phone_alarm_delete.py:23`）与 `family_metadata.json` 的 `easy` 不一致；`b2_task_manifest.json` 同时记录 `difficulty_numeric=2` 与 `difficulty_label="easy"`。
2. `b2_task_manifest.json` 的 `num_tests`（2–7）与 evaluation 源码里 `test.case` 的调用数（6–13+）不一致（例：`t2d5e8a` 源码 7 处断言、`num_tests=2`；`t3e8b5a` 6 处、`num_tests=2`）。`num_tests` 来自 `len(test_data)`（`export_task_manifest.py:55`），去重规则未文档化；pilot 文档"no-op 只通过 1 个弱测试"不能按断言数理解。
3. 文档过期：`extension/appworld-dev/README.md:18` 仍写"20 族 / 72 条"；`document/appworld_ext.md:346,358` 仍写"新族尚未进入学生/教师校准（当前校准只覆盖前 9 族）""20 族 / 72 条"，与 30 族/180 条和 30 族 smoke 矛盾。该文件自称"论文披露依据"，需同步。
4. `scripts/calibrate_families.py:35-45` 的 `FAMILIES` 仍是 9 族，`task_ids()` 缺族即 `SystemExit`；`:233` 的 `result["instruction"] = result.get("instruction","")` 是死代码（`:267` 覆盖）。
5. `scripts/audit_reference_solutions.py:56,59` 重复列了 `phone.access_token_from`（无害）。
6. `9a1c4e2/4c8e2a7/5e3a9d2/7b2d9f1` 的 setup 用 `tag.lower()` 选目标，而 solution 用 `search_notes(tags=[source_tag])`（大小写敏感）。当前 base DB 恰好全小写所以自洽；一旦出现 `"Quotes"` 就会生成"参考解过不了 verifier"的实例（生成期会 Fail 重试，但浪费轮次）。
7. `msh_dev_simple_note.py:43`、`msh_dev_note_archive.py:39`、`msh_dev_note_backup.py:45` 的 `rolling_get(["quotes"])` 只有一个取值，等于没有参数化。

---

# 四、要让这 30 族支撑论文结论，还缺什么

1. **干净留出集**：从 30 族之外新建 final 族，带准入检查（与现有 30 族的结构/API 相似度 < 阈值），生成后一次性冻结、不得再看 rollout；删除 `audit_semantic_families.py` 的 `transfer_ok` 豁免。
2. **实例级真实多样性**：把 18 个退化族的参数真正随机化（目标数、decoy 数、金额、日期偏移、文件名），并把"数字归一化后的 instruction 唯一率"和"private_data 结构签名分布"写进 `audit_b2_diversity.py` 的门槛。
3. **每实例负例 + 结构性替代解**：180 条全覆盖（至少 `_1/_3/_5`），替代解必须结构不同（分类后批量 vs 边查边改、不同 API 组合），不能只逆序；负例要有一条走 `world.evaluate()` 的端到端版本。
4. **边界 decoy**：日期等号（due == cutoff / due == today）、金额 `.xx5`、15/16 分钟间隔与跨午夜、重命名链与目标已存在、文件名格式边界。
5. **题面—检查一致性审计**：从 `specs.json` 读实际题面，逐条核对每个 `test.case` 断言是否在题面中被声明（可以让每族在 YAML 里列"断言 ↔ 题面句子"对照表，由 audit 校验）。
6. **难度校准**：每族 ≥3 实例 × ≥2 个真 seed（vLLM 请求带 seed），族级聚类的 CI；校准后允许改标签，但必须记录改前改后版本；`t3` 先重打分。
7. **统计方案**：写明 primary metric、样本量、族级聚类、多重比较处理；final 至少 30–50 条（现计划 24+）。
8. **可复现打包**：把 `root/data/tasks` 的 specs + ground_truth、negative logs、audit 输出一起入库；manifests 里的绝对路径改为相对路径或记录生成机器。
9. **与官方 test 的关系声明**：论文里必须写清扩展池不是 benchmark、官方 `test_normal/test_challenge` 冻结不用，且扩展池上的任何数字都不能与官方 TGC/SGC 相减。