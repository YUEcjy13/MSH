# B 线 AppWorld 0.2.0.dev0 开发副本

这是与 `dataset/appworld`（0.1.3 / data 0.1.0）完全隔离的 B 线环境，只用于任务生成与迁移可行性验证。

```text
repo/        AppWorld main 42b5bcf 的独立副本
env/         Python 3.11 venv
root/        开发用 APPWORLD_ROOT（完整 base DB + 自定义任务）
root_official/ 官方 0.2.0 数据参考副本（只读）
scripts/     环境清单、负例检查、任务 manifest、split 审计、语义审计、参考解 API 审计、9 族校准
configs/     custom_generators.yaml
manifests/   environment / b2_task / b2_split / custom_generator_audit / family_metadata / semantic_family_audit / reference_solution_audit
logs/        安装与生成日志
```

固定依赖：`pydantic==2.12.5`、`fastapi==0.121.3`、`starlette==0.50.0`。官方数据已带 API 文档；若从零构建，可用 `ApiDocCollection.build(...).save()`。

已完成：官方 `cf6abd2` 3 条 reference 实例；自定义 20 族（既有 4 族各 6 条 + 16 族各 3 条，共 72 条），全部通过参考解、verifier、no-op 检查；新增族每族 5–6 个负例和 1 个合法替代解，全部符合预期。自定义 pool 按模板族分 train/dev/eval，见 `manifests/b2_split_manifest.json`、`b2_task_manifest.json`、`custom_generator_audit.json`、`family_metadata.json` 和 `semantic_family_audit.json`、`reference_solution_audit.json`。

数据：`root_official` 是官方 0.2.0 数据（12 个完整 base DB；只读参考）；`root` 使用其完整 base DB，保留自定义任务，已移除 test 列表。早期 small-scale 生成目录以 `*_smallscale_*` 归档，不再作为当前数据。

**不要把这里生成的任务当作官方 benchmark；不要使用官方 test_normal/test_challenge。** 详细记录见 `../../document/appworld_b_line_pilot.md`。
