# P2/P3 实验协议（v1，2026-12-15）

> 目的：把“MSH 是否比固定档位/外部帮助方法更好”做成同失败集、同预算、可复现的对比。理论定义以 `MSH_CoEvolution_Research_Proposal.md` 为准。

## 1. 数据与 split

| split | 用途 | 参考解 |
|---|---|---|
| train 90 / 30 场景 | 训练、P1/P2 失败集 | 开放 |
| dev_val 27 / 9 场景 | 教学 harness 的 $\mathcal S_{\mathrm{val}}$、P1/P2 失败集 | 开放 |
| dev_sel 30 / 10 场景 | 模型/部署 harness 验收、checkpoint 选择 | 关闭 |
| test_normal 168、test_challenge 417 | 方法锁定后只报告一次 | 关闭 |

- 失败集：用当前 checkpoint 在 train 或 dev_val 上 rollout（`max_steps=40`，40960 上下文），取 `success=False`。
- **训练 token 必须保留决定性动作 $a^\star$**；完整轨迹超预算时用 Repair-Only 或决定性步感知截断，并记录训练视角。
- **SFT 数据只允许来自 train**。dev_val 失败可用于教学 harness 的 $\mathcal S_{\mathrm{val}}$ 与 P1/P2 描述统计，但 dev_val 修复轨迹不得进入模型 SFT，避免污染教学留出集；dev_sel/test 任何情况下不得进入训练。
- 同一轮所有 arm 必须使用**同一失败集、同一 seed、同一 $m,n,\beta$、同一教师预算口径**。
- dev_sel 只做接受检验，不用于修复/训练；test 只在最后报告。

## 2. P2 arm 定义（核心机制复现）

| arm | 实现 | 说明 |
|---|---|---|
| H0 warm-start | 直接评测 3ep 学生 | 完整专家模仿负对照 |
| L0–L4 固定档 | `repair_demo --fixed-level k` | 每个状态只允许一个档位 |
| random | `--random-level` | 均匀随机档位，不看结果 |
| CausalFlow-L4 | 定位 + `--fixed-level 4` | 反事实定位 + 教师动作拼接（最小编辑未单独实现，注明 core-mechanism） |
| AHEAD-hint | 定位 + `--fixed-level 1` | 失败步提示 + 学生重采样 |
| PSP-SFT | `scripts.collect_psp.py` | 任务级特权提示保留在 SFT，部署去掉 |
| Harness-Zero | `scripts.collect_hz.py` | 每步 PASS/REPLACE， reviewed SFT，部署去掉 reviewer |
| MSH (ours) | 默认全阶梯 + $\hat\kappa$ 选择 | 最小充分帮助 |
| 选择信号消融 | `--selection dependence/rarity/level` | HiLL/AHEAD 似然比、稀有度、最低档位 |

## 3. 预算与统计

- 单状态预算：定位 $K=3$ 个候选；每档 $m$ 个样本、每样本 $n$ 次无帮助续写；续写预算 $\max(40,k+16)$；$\beta=0.5$。
- 第一轮 smoke：$m=n=1$，失败集 5 个；确认实现与成本。
- 第二轮：$m=n=2$，失败集 10 个；正式比较。
- 成本四轴：环境步数/生成 token、教师 prompt/completion token、scorer 前向、训练 GPU 秒。
- 统计：按任务/场景配对 bootstrap；每个 arm 至少 3 个 seed 后才做最终结论。
- 指标：修复率（repaired/n）、档位分布、per-token $\hat\kappa$、verifier 成功率、TGC/SGC、平均成本。

## 4. P3 路由

- 输入：P1/P2 的簇级统计（`Rep_c`、`Cov_c`、$\bar\kappa_c$、$D_1$–$D_4$、externalization gain）。
- 规则：全部内化、全部外化、随机、fault-side、COVE 式、本文 $\bar\kappa_c$ + 可部署性。
- 第一版可部署性用 $D_1$（信息源规则）；后续比较 $D_2$–$D_4$。
- 外化组件先做 `runs/harness/h0_recovery_v1.json` 的 5 条失败恢复规则，做 H0 vs H0+component 的 dev_sel 对照与剪枝保留率。

## 5. 当前执行顺序

1. dev_val 27 题 rollout（阻塞：GPU）。
2. P1 扩到 10 个失败，$m=n=2$；多步失败用 `--iterative`。
3. P2 固定档位 + random + MSH（$m=n=1$，5 状态）→ 选 2–3 个最强基线做 $m=n=2$。
4. PSP-SFT / Harness-Zero 核心机制 smoke。
5. P3 路由与 H0+组件对照。

## 6. 已验证的负结果（不要重复）

- **全局 H0+ 文本规则**（5 条 auth/param/var/loop/submit 加到初始 prompt）：dev_sel TGC 0.40 / SGC 0.20，低于 H0 0.533 / 0.30；token +659/题。不要再用全局提示堆叠。
- **动态 RecoveryHook**（错误后向 observation 注入 note）：TGC 0.367 / SGC 0.20（28/30 有效），仍显著低于 H0；带 note 的任务成功率更低。文本 note 会干扰模型。
- 结论：外化若要做，必须是**结构性组件**（真正改变动作空间或观测格式），或者走 MSH 的单步修复 + 加权 SFT；不要用“更多提示”充当外化。
- 评测上下文：`max_model_len=40960`，`MSH_VLLM_MAX_TOKENS=512`（学生单步动作通常 ~100 tokens），避免 40k 附近请求超限。
