# AppWorld B 线 pilot：独立新版环境与任务生成（2026-12-16）

> 目的：在 A 线等待 GPU 的间隙，完成 B0/B2 的 CPU 侧准备：建立与 0.1.3 完全隔离的 AppWorld 0.2.0 开发环境，证明官方任务生成器和新模板都能生成、执行参考解并通过 verifier，并用负例检查 verifier 不会误接受。
>
> 范围：只做工程可行性验证；**不训练模型、不启动 GPU、不使用官方 test_normal / test_challenge、不把自定义任务当作正式 benchmark**。
>
> **2026-12-17 更新**：pilot 已扩展到 20 族、72 条任务；新增族与审计细节见 `document/appworld_ext.md`。本文件保留 2026-12-16 的 4 族工程记录。

## 1. 隔离边界

所有 B 线产物在：

```text
MSH/extension/appworld-dev/
  repo/        AppWorld main 的独立副本（42b5bcf）
  env/         独立 Python 3.11 venv
  root/        开发用 APPWORLD_ROOT（完整 0.2.0 base DB + 自定义 tasks）
  root_official/ 官方 0.2.0 数据参考副本（只读使用，不写自定义任务）
  scripts/     B 线脚本
  logs/        安装、生成、验证日志
  manifests/   环境与版本清单
```

未写入旧版 `dataset/appworld`，未修改旧版 0.1.3 的任何文件，未使用旧版 adapter 或 F0 轨迹。

## 2. B0：隔离安装与版本核验

### 2.1 版本

| 项 | 值 |
|---|---|
| AppWorld package | `0.2.0.dev0` |
| git commit | `42b5bcf3cd334fee33f0c37c02070a9f5807add5` |
| Python | 3.11.18 |
| data / DB 常量 | `0.2.0` |
| 隔离 repo | `extension/appworld-dev/repo` |
| 隔离 root | `extension/appworld-dev/root` |

环境清单：`extension/appworld-dev/manifests/environment_manifest.json`。

### 2.2 依赖兼容性

直接按 `pyproject.toml` 安装最新依赖会失败；实测需要显式固定：

```text
pydantic==2.12.5
fastapi==0.121.3
starlette==0.50.0
```

原因：

- 最新 pydantic 2.14 + fastapi 0.168 在 import 阶段触发 `match_type()` 参数不兼容；
- fastapi 0.168 移除了 `Path(..., embed=...)`，而 AppWorld 0.2.0 的 app 路由仍在使用；
- 固定上述版本后 `appworld` import、API 文档构建、TestClient、任务生成均正常。

安装日志：

- `logs/pip_install_pypi.log`
- `logs/pip_pydantic_2_12_5.log`
- `logs/pip_fastapi_0121.log`
- `logs/install_repo.log`

### 2.3 官方数据与 base DB

先尝试在登录节点用 `generate/data/*.py --small_scale` 自建 base DB，部分 app 被外部 `SIGKILL`（`rc=137`，RSS 约 240 MB，未观察到项目 cgroup OOM 计数增加）。为避免把不完整库带进 B2，改用官方 0.2.0 数据 bundle：

```bash
BASE=.../extension/appworld-dev
$BASE/env/bin/appworld download data \
  --root $BASE/root_official --version 0.2.0 --without-setup
```

结果：

```text
bundle: data-0.2.0.bundle（34,908,601 bytes）
解包后：135 MB
base_dbs: 12 个 app，全部非空，version.txt = 0.2.0
data/tasks: 733 个 task 目录（官方参考副本，不用于自定义池）
data/datasets: train 90 / dev 57 / test_normal 168 / test_challenge 417
```

开发 root `extension/appworld-dev/root` 只从官方副本复制 `base_dbs`、`api_docs` 和 `train/dev` 列表；**官方 test 列表已从开发 root 移除，官方 test task 不读取、不使用**。B2 任务重新在完整 base DB 上生成并验证。

API 文档仍保留独立构建脚本作为后备；当前官方 bundle 已带 `api_docs/standard/*.json`。

base DB 版本文件：

```text
extension/appworld-dev/root/data/base_dbs/version.txt = 0.2.0
```

### 2.4 许可

- 代码：Apache-2.0。
- `.bundle` 保护部分：Apache-2.0 + 额外要求——其公开再分发或衍生必须保持加密格式。
- 本 B 线只在项目内本地解包和使用，不公开、不再分发受保护源码或衍生文本。

## 3. B2：任务生成最小可行性

### 3.1 官方同模板实例

用官方 `simple_note` 生成器 `cf6abd2` 生成 3 条同模板实例：

| task_id | activity | done_or_not | verifier 测试数 | 参考解 | no-op |
|---|---|---|---:|---|---:|
| `cf6abd2_1` | Staying in an overwater bungalow | done | 8 | 通过 | 1/8 |
| `cf6abd2_2` | Taking a photography expedition | not done | 8 | 通过 | 1/8 |
| `cf6abd2_3` | Scuba diving in the Great Barrier Reef | done | 8 | 通过 | 1/8 |

参考解实际执行成功，状态型 verifier 通过；no-op 只通过 1 个弱测试，说明任务不是空操作即可完成。

日志：`extension/appworld-dev/logs/official_simple_note_full_db_3x.log`。

这 3 条只是官方生成器 smoke/reference，任务 id 可能与官方数据集 id 重名，已移到 `extension/appworld-dev/root/data/tasks_reference/`，**不进入自定义 pool，也不写入 pool manifest**。

任务清单：`extension/appworld-dev/manifests/b2_task_manifest.json`（24 条自定义任务；按模板族分 train/dev/eval，见 `b2_split_manifest.json`）。

### 3.2 新模板族 1：批量标签与取消置顶

新增开发任务生成器：

```text
extension/appworld-dev/repo/generate/tasks/task_generators/msh_dev_simple_note.py
generator_id: 9a1c4e2
```

任务：

> For every Simple Note tagged "quotes", add the tag "archive-2025" and unpin it. Do not modify any other note.

任务生成方式：

```bash
cd extension/appworld-dev/repo
APPWORLD_ROOT=$BASE/root PYTHONPATH=. PYTHONHASHSEED=0 \
  $BASE/env/bin/python generate/tasks/generate_and_validate_tasks.py \
  9a1c4e2 --generator_num_tasks 3 --skip_rule_checks
```

生成 6 个实例，全部通过；下表列前 3 条示例：

| task_id | 目标笔记数 | verifier 测试数 | 参考解 | no-op |
|---|---:|---:|---|---:|
| `9a1c4e2_1` | 3 | 5 | 通过 | 1/5 |
| `9a1c4e2_2` | 3 | 5 | 通过 | 1/5 |
| `9a1c4e2_3` | 3 | 5 | 通过 | 1/5 |

测试覆盖：

1. 只有 `simple_note.Note` 发生变化；
2. 没有新增或删除笔记；
3. 被更新的笔记 id 集合恰好等于目标集合；
4. 每个目标笔记的 tags 等于“原 tags + 新 tag”；
5. 每个目标笔记 `pinned=False`，且除 `updated_at` 外没有其他字段变化。

`--skip_rule_checks` 只用于 pilot：该新模板暂无配套 YAML，尚未做官方代码/YAML 同步检查。正式加入扩展池前必须补齐 YAML、docstring 同步和规则检查。

### 3.3 新模板族 2：跨应用笔记备份

新增生成器：

```text
extension/appworld-dev/repo/generate/tasks/task_generators/msh_dev_note_backup.py
generator_id: 7b2d9f1
required_apps: file_system + simple_note
```

任务：

> For every Simple Note tagged "quotes", save a backup at "~/note_backups/<note_id>.txt" with its title on the first line and content on the following lines, then unpin the note. Do not modify any other note or file.

生成 6 个实例，全部通过；下表列前 3 条示例：

| task_id | 目标笔记数 | verifier 测试数 | 参考解 | no-op |
|---|---:|---:|---|---:|
| `7b2d9f1_1` | 3 | 5 | 通过 | 0/5 |
| `7b2d9f1_2` | 3 | 5 | 通过 | 0/5 |
| `7b2d9f1_3` | 3 | 5 | 通过 | 0/5 |

这个族覆盖：

- Simple Note 查询与 `file_system` 文件创建；
- 文件名由任务无关的 `note_id` 决定，避免标题中的空格/特殊字符；
- 文件内容与笔记 title/content 精确对应；
- 目标笔记取消置顶；
- 其他笔记、其他文件不能变化。

跨应用负例检查（`scripts/negative_verifier_cross_app.py`）：`no_op`、`missing_file`、`wrong_content`、`extra_file`、`missing_unpin`、`extra_note_edit` 全部被拒绝；改变文件创建顺序的合法替代解被接受。

日志：

- `extension/appworld-dev/logs/cross_app_task_3x.log`
- `extension/appworld-dev/logs/negative_verifier_cross_app_final.log`

### 3.4 新模板族 3：条件式 tag 替换

新增生成器：

```text
extension/appworld-dev/repo/generate/tasks/task_generators/msh_dev_quote_archive.py
generator_id: 4c8e2a7
```

任务：

> For every pinned Simple Note tagged "quotes", replace that tag with "quotes-archived" and unpin it. Do not modify unpinned quote notes or any other note.

由于 base data 通常只有一个 pinned quotes 笔记，setup 会在保留至少一个 unpinned quotes decoy 的前提下，把另一个 quotes 笔记临时置顶，使目标数达到 2；这属于任务初始状态，不是 verifier 放水。

生成 6 个实例，全部通过；下表列前 3 条示例：

| task_id | 目标笔记数 | verifier 测试数 | 参考解 | no-op |
|---|---:|---:|---|---:|
| `4c8e2a7_1` | 2 | 5 | 通过 | 1/5 |
| `4c8e2a7_2` | 2 | 5 | 通过 | 1/5 |
| `4c8e2a7_3` | 2 | 5 | 通过 | 1/5 |

这个族覆盖条件过滤：只改 pinned 且带 source tag 的笔记，unpinned 同 tag 笔记和其他笔记必须保持不变。

负例检查（`scripts/negative_verifier_quote_archive.py`）：`no_op`、`partial_targets`、`wrong_tag_value`、`still_pinned`、`edit_unpinned_decoy`、`extra_note_edit` 全部被拒绝；只改变更新顺序的合法替代解被接受。

日志：

- `extension/appworld-dev/logs/quote_archive_3x.log`
- `extension/appworld-dev/logs/negative_verifier_quote_archive.log`

### 3.5 新模板族 4：多阶段归档

新增生成器：

```text
extension/appworld-dev/repo/generate/tasks/task_generators/msh_dev_note_archive.py
generator_id: 5e3a9d2
```

任务：

> For every unpinned Simple Note tagged "quotes", append "Archived: {archive_date}" and create a new note titled "{archive_title}" listing their titles. Do not modify pinned quote notes or any other note.

这是一个多阶段任务：先批量更新笔记内容，再创建一个派生索引笔记；同时要求 pinned quote 笔记保持不变。

生成 6 个实例，全部通过：

| task_id | 目标笔记数 | verifier 测试数 | 参考解 | no-op |
|---|---:|---:|---|---:|
| `5e3a9d2_1` | 2 | 5 | 通过 | 0/5 |
| `5e3a9d2_2` | 2 | 5 | 通过 | 0/5 |
| `5e3a9d2_3` | 2 | 5 | 通过 | 0/5 |

负例检查（`scripts/negative_verifier_note_archive.py`）：`no_op`、`missing_index`、`wrong_index_content`、`missing_target_update`、`wrong_archived_line`、`extra_note_edit` 全部被拒绝；改变目标更新顺序的合法替代解被接受。

日志：

- `extension/appworld-dev/logs/note_archive_3x.log`（后续已扩到 6 条，见 `expand_6x_families.log`）
- `extension/appworld-dev/logs/negative_verifier_note_archive_final2.log`

### 3.6 负例检查

用 `scripts/negative_verifier_check.py` 直接构造六类坏终态，不依赖模型 rollout：

| 负例 | 含义 | 结果 |
|---|---|---|
| `no_op` | 什么都不做 | 拒绝，4 个测试失败 |
| `wrong_target_only` | 只改非目标笔记 | 拒绝，3 个测试失败 |
| `partial_targets` | 只改一个目标笔记 | 拒绝，3 个测试失败 |
| `wrong_tag_value` | 目标笔记都改了，但加错 tag | 拒绝，2 个测试失败 |
| `wrong_pinned` | tag 对，但置顶状态错 | 拒绝，2 个测试失败 |
| `extra_target_edit` | 改完目标后又多改一个非目标 | 拒绝，2 个测试失败 |

结论：当前 verifier 能区分“正确目标集合 + 正确终态”与漏做、错对象、错 tag、错置顶状态、额外副作用；同时用“只改变 tag 顺序”的替代解检查，verifier 接受该合法替代解（`success=True`）。

日志：`extension/appworld-dev/logs/negative_verifier_full_db.log`。

### 3.7 自定义生成器 YAML/规则审计

AppWorld 官方 YAML schema 有一个结构性限制：`TaskGeneratorSchema` 假设**一个 apps 组合文件只对应一个 generator**（例如 `simple_note.yaml` 只有 `cf6abd2`），而 B2 有多个 generator 共用 `simple_note`。因此不能把 4 个自定义 generator 直接塞进受保护的官方 YAML 文件，也不能靠官方 `validate_file_path` 通过。

B2 采用独立的开发期审计：

```text
configs/custom_generators.yaml
scripts/audit_custom_generators.py
manifests/custom_generator_audit.json
```

审计内容包括：

- YAML 中声明的 id、source、required_apps、allowed_apps、family split、instruction template 与实际类一致；
- 4 个生成器都通过官方的 `validate_setup_code`、`validate_solution_code`、`validate_evaluation_code`；
- 每族 6 条任务，任务均通过参考解验证；
- 负例日志全部拒绝坏终态，合法替代解被接受；
- split manifest 的 family split 与 YAML 一致。

结果：

```text
generators = [9a1c4e2, 7b2d9f1, 4c8e2a7, 5e3a9d2]
errors = []
```

仍然使用 `--skip_rule_checks` 的原因不是代码检查失败，而是官方 YAML 文件名/单 generator schema 与自定义多 generator 的开发方式冲突；这一点已明确记录，不伪造“官方规则已通过”。

## 4. 这次证明了什么

- B 线可以独立安装、解包、构建 API 文档，并取得完整官方 0.2.0 base DB；
- 官方 TaskGenerator 能生成并验证任务；
- 新模板族可以用同一套 `setup/solution/evaluation` 机制生成多个实例；
- 参考解、状态 verifier、no-op 检查和负例检查都能跑通；
- 不需要 GPU，没有触碰旧版数据与官方 test。

### 4.1 状态表

| 项 | 状态 |
|---|---|
| B0 独立环境、版本、许可核验 | 通过 |
| B0 完整 base DB | 通过：官方 0.2.0 bundle，12 个 app 全部非空 |
| B2 官方同模板实例 | 通过（3/3） |
| B2 单应用新模板 | 通过（6/6） |
| B2 跨应用新模板 | 通过（6/6） |
| B2 条件式新模板 | 通过（6/6） |
| B2 多阶段模板 | 通过（6/6） |
| B2 负例/替代解 | 通过（4 族各 6 类负例拒绝；4 类合法替代解接受） |
| B2 模板族级 split | 通过：4 个自定义族，共 24 条 |
| B2 完整扩展池 | pilot 4 个族 × 6 条；YAML/规则审计已做，模型 rollout 仍未开始 |

## 5. 还没证明什么

- **不是 benchmark**：自定义任务不能用于报告 TGC/SGC，也不能替代官方 AppWorld test；
- **不是完整 B2**：目前有 4 个新模板族（单应用多约束、跨应用备份、条件式 tag 替换、多阶段归档），共 24 条；还没有真正跑模型；
- **规则检查未闭环**：新模板暂用 `--skip_rule_checks`，缺少 YAML 和 docstring 同步；
- **版本仍非正式 release**：`0.2.0.dev0` 不是官方稳定 benchmark；不能把新版成绩和旧版 0.1.3 直接相减。

## 6. 下一步（仍为 CPU，不抢 A 线 GPU）

1. 模型侧 rollout 需要 GPU，暂不做；
2. 继续增加模板族或每族实例数，并保持模板族级 split 审计；
3. 在 manifest 中补生成 seed 和更细的参考解/verifier provenance；
4. 只有 A 线达到“初步正向”且 B0/B1/B2 通过后，才讨论把新版作为扩展开发池接入 MSH。

## 7. 复现命令摘要

```bash
ROOT=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$ROOT/extension/appworld-dev
cd $BASE/repo
export APPWORLD_ROOT=$BASE/root PYTHONPATH=. PYTHONHASHSEED=0
export PATH=$BASE/env/bin:$PATH

# 官方 0.2.0 数据（仅一次；写入独立 root_official）
$BASE/env/bin/appworld download data \
  --root $BASE/root_official --version 0.2.0 --without-setup

# 官方模板
python generate/tasks/generate_and_validate_tasks.py \
  cf6abd2 --generator_num_tasks 3 --skip_rule_checks

# 单应用模板
python generate/tasks/generate_and_validate_tasks.py \
  9a1c4e2 --generator_num_tasks 3 --skip_rule_checks

# 跨应用模板
python generate/tasks/generate_and_validate_tasks.py \
  7b2d9f1 --generator_num_tasks 3 --skip_rule_checks

# 条件式模板
python generate/tasks/generate_and_validate_tasks.py \
  4c8e2a7 --generator_num_tasks 3 --skip_rule_checks

# 三类负例/替代解
python $BASE/scripts/negative_verifier_check.py 9a1c4e2_1
python $BASE/scripts/negative_verifier_cross_app.py
python $BASE/scripts/negative_verifier_quote_archive.py

# 环境/任务/split 清单
python $BASE/scripts/collect_manifest.py
python $BASE/scripts/export_task_manifest.py
python $BASE/scripts/audit_task_pool.py
```
