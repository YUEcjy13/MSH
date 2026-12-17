# document/ 文档索引（2026-12-15）

## 唯一方法理论依据

- **`MSH_CoEvolution_Research_Proposal.md`**
  - 当前唯一有效的方法理论文档。
  - 所有方法定义、公式、贡献边界、实验解释以它为准。

## 当前工程与实验文档

| 文档 | 用途 |
|---|---|
| `full_framework_design.md` | 全方法链路的工程接口、外化/教学进化设计、artifact 布局 |
| `implementation_plan.md` | 早期实施计划与已锁定工程决策（部分内容可能已被新设计取代） |
| `full_experiment_plan.md` | F0–F4 全量实验阶段与验收 |
| `experiment_protocol.md` | P2/P3 实验协议、split 使用规则、baseline 定义 |
| `progress.md` | 按时间记录的进展、结果、失败与决策 |
| `experiment_results.md` | 正式实验的详细配置、数据来源、结果与结论（只记录非 smoke 实验） |
| `appworld_task_generation_feasibility.md` | AppWorld 官方任务生成基础设施与扩展任务池可行性评估 |
| `appworld_b_line_pilot.md` | B 线独立 0.2.0 环境、base DB、官方任务与新模板 pilot 的实测记录 |
| `appworld_ext.md` | AppWorld 扩展数据集：构建思路、30 族 / 180 条、难度/split、质量门槛与 final 计划 |
| `appworld_ext_calibration.md` | 30 族 / 180 条版本的 Qwen3-4B / 教师校准 smoke 结果与限制 |
| `gpt_advice_response_20261217.md` | 对 GPT 代码/数据审查的逐条核对、修复与未完成项 |
| `b2_verifier_audit_20261217.md` | B2 逐族 verifier 风险核对、实例级 no-op 与残余边界 |

## 参考材料

- `reference_paper.md`：文献综述与出处；
- `reading_notes/`：逐篇论文笔记（g1–g9）；
- `figures/`：示意图；
- `智算平台(GPU)使用—大数据计算中心.pdf`：平台使用说明。

## 历史归档（只读，不作为当前依据）

- `archive_method_docs/`：
  - `MSH_CoEvolution_Research_Proposal_v0.3.md`
  - `Minimal_Sufficient_Help_Research_Spec_v0.2.md`
  - `Learning_Aligned_Harness_Evolution_Research_Spec_v0.1.md`
  - `idea_assessment.md`
  - `plan_P0.md`

这些是 v0.1–v0.3 的历史版本、旧评估和旧执行计划。保留用于追溯，但**不再作为方法理论或实现依据**；新工作统一引用 `MSH_CoEvolution_Research_Proposal.md`。

## 维护规则

1. 方法理论只改 `MSH_CoEvolution_Research_Proposal.md`；方法优化直接在该文件修改，不再另建版本号。
2. 工程实现以 `full_framework_design.md` 和代码为准；实验口径以 `full_experiment_plan.md` / `experiment_protocol.md` 为准。
3. 不再把 `archive_method_docs/` 的内容复制进新文档；需要引用历史时明确标注“历史版本”。
