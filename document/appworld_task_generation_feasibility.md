# AppWorld 扩展任务池可行性评估（2026-12-16）

> 目的：判断能否在后期为 MSH 构建**独立的 AppWorld 扩展进化任务池**；本文只做可行性评估和前期准备，不启动生成实验。

## 1. 已核对的仓库

- `code/repos/appworld`：官方 main，commit `42b5bcf`（2026-09-03），`appworld==0.2.0.dev0`。
- `code/repos/appworld-v0.1.3.post1`：官方 tag `v0.1.3.post1`，commit `66ad809`。
- 现有 benchmark：`appworld==0.1.3.post1`，data `0.1.0`，base DB `dataset/appworld/data/base_dbs/version.txt = 0.1.0`。

## 2. 官方确实提供生成基础设施

main 仓库包含：

| 组件 | 路径 | 作用 |
|---|---|---|
| Base DB 生成 | `generate/data/all.py` | 程序化生成 100+ 表、约 370K 行的基础数据库；约 45–60 分钟；**不需要 LLM** |
| Task Generator DSL | `generate/tasks/task_generators/base.py` | `_setup` / `solution` / `evaluation` 三件套；支持 YAML/Python 生成器 |
| 生成+验证 | `generate/tasks/generate_and_validate_tasks.py` | 实例化任务、运行 validation solution、用 verifier 验证 |
| 任务结构 | `Task` + `GroundTruth` | instruction、supervisor、初始 DB、public/private data、answer、evaluation.py、solution |
| 自动审查 | `generate/tasks/auto_review_task_generator.py` | 基于 libcst 的代码规范化/审查，不是 LLM 生成器 |
| App 开发 | `guides/developing_new_apps.md` | 新 app 的 models/APIs/factories/tests/data 规范 |
| 任务生成指南 | `guides/generating_base_database_and_tasks.md`、`guides/developing_new_task_generators.md` | 官方工作流与规则 |

main 的公开 task-generator bundle 解包后有 13 个 YAML 场景族，覆盖：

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

没有 Amazon/Gmail 的公开生成器；这与官方把 Amazon/Gmail 主要放在 Challenge 的设定一致。

## 3. 关键阻塞：版本不一致

| 项 | 当前项目 | main 生成栈 |
|---|---|---|
| appworld | 0.1.3.post1 | 0.2.0.dev0 |
| data/DB | 0.1.0 | 0.2.0 |
| pydantic | 旧版 | 要求 >= 2.12 |
| cryptography | 旧版 | 要求 >= 47 |
| task generator | v0.1.3 公开 tag **没有 generate/ 目录** | main 有，但对应 0.2.0 |

直接后果：

- main 的 `BaseTaskGenerator` 会检查 `task.db_version == DB_VERSION`；当前 base DB 是 0.1.0，main 期望 0.2.0，**不能直接生成**。
- v0.1.3.post1 公开 tag 不含 `generate/` 与 `guides/`；0.1.3 的任务生成器在 protected bundle / private repo 中，公开 tag 无法直接取得。
- 若用 main 的 0.2.0 生成器，就必须配套 0.2.0 base DB、app 代码和依赖环境；生成出的任务不能直接混入当前 0.1.3 benchmark，否则评测口径不一致。

## 4. 三种可行路线

### 路线 A：在 0.1.3 上写“小型自定义生成器”（推荐用于小规模开发池）

不依赖 main 的完整 generator 栈，直接使用当前已安装的：

- `appworld.task.Task`
- `appworld.ground_truth.GroundTruth`
- `dataset/appworld/data/base_dbs`（0.1.0）
- 现有 app APIs / verifier

为 3–5 个新场景手写：

```text
setup: 选择 supervisor、构造初始 DB、生成 instruction/public/private/answer
solution: 用现有 API 写参考解
evaluation: 用 models.changed_records / test.case 写状态 verifier
```

优点：

- 与当前 0.1.3 环境、学生、verifier 完全兼容；
- 可先做 3–5 条 pilot，成本可控；
- 参考解/evaluation 只用于自有开发池，不碰官方 test；
- 可以避免 Amazon/Gmail 未见应用泄漏。

缺点：

- 需要自己写 setup/solution/evaluation，不能直接复用 13 个官方生成器；
- 任务数量和多样性有限，不能替代完整 benchmark；
- 需要严格做 reset/replay、side-effect、verifier 审计。

### 路线 B：建立独立的 AppWorld 0.2.0 生成环境

在项目内新建：

```text
MSH/envs/appworld-gen
MSH/extension/appworld-0.2.0/
```

安装 main 的 `[all]` 依赖，运行 `generate/data/all.py` 重建 0.2.0 base DB，再运行官方 13 个 TaskGenerator。

优点：

- 直接使用官方生成/验证基础设施，质量最高；
- 可批量生成同模板族任务。

缺点：

- 生成的是 **0.2.0 独立 benchmark**，不能与当前 0.1.3 结果直接比较；
- 需要单独的环境、数据、基座适配和评测协议；
- 生成/验证仍要大量人工审计；
- 45–60 分钟 base DB + 任务生成成本；protected bundle 许可要遵守。

### 路线 C：使用官方 Test-Challenge / Test-Normal 的一部分

**不推荐，也不应执行。**

官方 README 明确规定：

- test 只用于测试并获取 aggregate score；
- 不允许看逐题报告、按 test 错误调 prompt/超参、做逐题分析；
- Challenge 还承担未见应用（Amazon/Gmail）泛化职责。

把 Challenge 加入训练/开发池，即使保留一部分 task 作为“最终测试”，也无法恢复官方 Challenge 的未见应用 OOD 设定。

## 5. 建议

**现在不启动任务生成。** 先把 current MSH 的 κ 加权、数据规模和评测可靠性验证完；如果后期确实需要扩大开发集，优先做：

1. **路线 A 的 3–5 个 pilot**：只使用 phone/venmo/splitwise/spotify/simple_note/file_system，不引入 Amazon/Gmail；
2. pilot 通过后，再决定是否扩展到 20–40 个独立开发任务；
3. 任务按**模板族**隔离，不能只按 task_id 切分；兄弟任务（只改姓名/金额/日期）必须落在同一 split；
4. 官方 test_normal / test_challenge 全程冻结，不参与任何生成、训练、调参或选择；
5. 所有生成任务、参考解、verifier 保存在项目内，遵守 protected bundle 的加密/不公开再分发要求；
6. 新开发池只能作为 **development / curriculum / variance estimation**，最终论文仍需报告官方 test 的 aggregate 结果，不能把自定义池冒充官方 Challenge。

## 6. 若要启动 pilot，最小准备清单

- [ ] 在 `MSH/extension/appworld-dev/` 建立独立 APPWORLD_ROOT，不修改 `dataset/appworld`；
- [ ] 写 3–5 个 TaskGenerator（setup/solution/evaluation）；
- [ ] 用当前 0.1.3 `Task`/`GroundTruth` 保存任务；
- [ ] 对每个任务做：初始状态可重置、参考解可解、verifier 通过、无副作用、可重放；
- [ ] 按模板族/场景族划分 train/dev/eval，确保与官方 test 无重叠；
- [ ] 记录生成 seed、模板族、app 集合、难度、reference hash、verifier hash；
- [ ] 只用 train 或自定义 dev 做 SFT/教学；官方 test 继续冻结。

## 7. 结论

- **基础设施存在**：AppWorld 官方确实提供 Base DB、TaskGenerator、生成+验证、verifier、任务生成指南。
- **但不能直接拿来即用**：当前项目锁定 0.1.3/data0.1.0，公开 v0.1.3 tag 不含生成器；main 是 0.2.0.dev0，直接生成会触发 DB 版本不兼容。
- **评估时建议近期不生成**；先把 MSH 核心内化链路（κ 权重、数据规模、评测功效）做扎实。后续 B0/B2 已按用户要求先行完成工程验证，见 §8。
- **后期最小可行方案**是路线 A：在 0.1.3 上写 3–5 个自定义开发任务，按模板族隔离，不碰官方 test。

## 8. 2026-12-16 后续实测（B0/B2）

- 已在 `extension/appworld-dev/` 建立独立 0.2.0.dev0 环境（commit `42b5bcf`），未写入旧版数据。
- 依赖需固定 `pydantic==2.12.5`、`fastapi==0.121.3`、`starlette==0.50.0`；最新版本存在 import 与 `Path(embed=...)` 不兼容。
- 官方 0.2.0 数据 bundle 可下载（`data-0.2.0.bundle`，34,908,601 bytes）；已解包到 `root_official`，12 个 app 的 base DB 全部完整，开发 root 已使用完整库，并移除 test 列表。
- 官方 `simple_note` 生成器 `cf6abd2` 生成 3 条 reference 实例并通过；自定义 4 个模板族 `9a1c4e2`、`7b2d9f1`（simple_note + file_system）、`4c8e2a7`、`5e3a9d2` 各 6 条，共 24 条并通过；四族各 6 类负例全部被 verifier 拒绝，合法替代解被接受。
- 自定义 pool 按模板族分 train/dev/eval（`9a1c4e2`/`5e3a9d2`→train，`7b2d9f1`→dev，`4c8e2a7`→eval），审计无重复指令、无官方 train/dev id 重叠；官方 `cf6abd2` 仅作 reference。
- 自定义 generator 的 YAML 元数据与官方 code-level 检查由 `configs/custom_generators.yaml`、`scripts/audit_custom_generators.py` 审计，errors=[]。
- 详细记录：`document/appworld_b_line_pilot.md`。新版仍只作扩展开发环境，不替代 0.1.3 正式 benchmark。
