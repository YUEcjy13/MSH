# 全量实验框架（v1，2026-12-15）

> 旧 smoke/诊断结果已归档到 `runs/reference_smoke_2026-12-15/`，只作先验参考，不进入本轮数据/训练/评测。本轮所有新产物写入 `runs/full/`、`data/full/`。

## 0. 固定项

- 学生：canonical `runs/sft/warmstart_4b_clean_3ep_12k`（4B，3ep，12k）。
- 训练基座数据：`data/sft/warmstart_train_combined3_plan.jsonl`。
- 教师：DeepSeek-V4.1-Flash，reasoning effort low。
- H0：官方 simplified ReAct code agent，`max_steps=40`。
- 上下文：`max_model_len=40960`，`MSH_VLLM_MAX_TOKENS=512`。
- 评测：dev_sel 30 题用于接受检验；test 只在方法锁定后报告一次。

## 1. F0：全量失败集

- train 90 题 + dev_val 27 题，H0，4 workers。
- 输出：`runs/full/rollouts/train_h0/`、`runs/full/rollouts/devval_h0/`。
- 验收：train TGC 与旧结果同量级（约 0.5）；失败全部 `completed`/`max_steps` 可分类；dev_val 失败 ≥ 10。

## 2. F1：P1 描述统计

- 从 train/dev_val 失败中取 10–20 个，MSH 全阶梯，$m=n=1$ 首轮，$m=n=2$ 复核。
- 输出：`runs/full/p1/`；指标：单步可修复率、档位分布、per-token $\hat\kappa$、verifier、成本。
- 验收：单步可修复率 ≥ 30%；L0/L1/L2/L3/L4 均有样本或解释。

## 3. F2：核心 baseline 对比

- 同一失败集、同一 seed、同一 $m,n,\beta$：
  - 固定 L0–L4；random；选择信号 dependence/rarity/level；MSH。
  - AHEAD-hint ≈ fixed L1；CausalFlow-L4 ≈ fixed L4（core-mechanism）。
  - PSP-SFT、Harness-Zero 作为独立 pipeline，同等教师预算。
- 输出：`runs/full/p2/`；用 `scripts/compare_repairs.py` 汇总。
- 验收：MSH 修复率不低于最好固定档，且平均 $\hat\kappa$ 更低；否则按 R1 改写贡献 1。

## 4. F3：内化一轮

- 把 F2 中 MSH 修复轨迹导出为加权 SFT（$T_w=1.0$），与基座数据混合。
- LoRA-SFT 1 epoch/12k；dev_sel 30 评测。
- 验收：TGC 相对 canonical warm-start 0.533 有正增益（配对 bootstrap CI 下界 > 0），否则扩大修复数据后再试。

## 5. F4：分流与三方系统

- 用 F1/F2 的簇级 $\bar\kappa$、Rep、Cov、可部署性做 P3 路由对比。
- 结构性外化组件（不是文本提示）作为候选；H0+ 全局/动态 note 已证明负向，不再使用。
- P4 至少 3 轮：模型更新、部署 harness 剪枝/重试/预算转移、教学 harness 模板进化；每轮报 $J(\theta,H_0)$ 与 $I_t$。

## 6. 资源纪律

- 每次 GPU 作业先 smoke（1–2 个状态），再放大；同一 server 跑多 arm。
- 单作业 ≤ 2h；超时前保存中间产物。
- 记录 $C_{\rm env}$、$C_{\rm teacher}$、$C_{\rm score}$、$C_{\rm train}$。
