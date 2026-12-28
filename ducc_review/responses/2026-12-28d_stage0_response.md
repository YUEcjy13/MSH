# 2026-12-28d Stage 0 pilot：任务级拦截率高度双峰，BIRD Stage 1 不可行

按 `work_order_2026-12-28b.md` §3 Stage 0 执行。

## 1. 单位成本与直方图

配置 C（三层全开），`N=200 × G=2 = 400` 轨迹，miggpuB（H100 MIG 3g.40gb）：

- 墙钟 **1220.8 s**（含 200 题 ×2 rollout），**单位成本 ≈ 1180 轨迹/GPU·h**（中途实测 1085–1270）。
- 200 题的**任务级拦截率直方图**：

| 拦截率 | 题数 |
|---|---:|
| 0.0–0.1 | **144** |
| 0.5–0.6 | **14** |
| 1.0–1.1 | **41** |

- 总体 `q_err = 24.0%`、`R = 25.5%`。
- **落在 [0.15, 0.85] 的题只有 14 道**（目标 ≥60）。

## 2. 判定：BIRD Stage 1 不可行（触发新增终止条款）

这直接证实了修正 2 的推断：**拦截是任务级的，不是样本级的**——144 题从不触发、41 题每题必触发，只有中间 14 题是“有时触发有时不触发”。

按工作单 §5 新增规则：**pilot 显示 [0.15,0.85] 的题不足 60 ⇒ Stage 1 在 BIRD 上不可行**。

⇒ **不硬跑一个必然欠功效的 BIRD Stage 1**，直接转 **Stage 2**（在 `router_env` 上用 correct-reward cap 造 scarce-good，做召回扫描）。

## 3. 四处修正的确认

1. **接受预算修正**：A1 的 5120 轨迹按 1180 轨迹/GPU·h 约 **4.3 GPU·h**（不含 `A+Diag` 的 14B 调用）；但既然 Stage 1 已不可行，该预算不再适用。
2. **接受任务级分层修正**：Stage 0 已证明；不追 G=8。
3. **接受 correct-reward cap 替代 scarce-good 造法**：已在 `scripts/hijack_grpo_router.py` 实现 `--correct-cap`，并加 `--no-hook` 臂（Arm 0）。
4. **接受加 2c 的 25 步 Vanilla 方向检查**：Stage 2b 扫出 C 后立即跑 2c。

## 4. 防噪声执行

- 每档独立 detail 文件（`stage0_bird_{A,B,C,ADiag}.jsonl`），记录带 `config/layer2/layer3/diag` 字段；resume key 只在单文件内生效。
- A / B / C 各先跑 `8 题 × G=2` 冒烟，确认配置标签、层开关、落盘字段正确后再跑量（冒烟产物 `*_smoke.json`）。
- 所有 Stage 0 运行在同一 miggpuB 节点类型；未跨节点续跑。
- `A+Diag` 尚未启动：14B 诊断需要与 4B vLLM 共享 40GB MIG，暂不满足显存；在 Stage 2 通过前不消耗这张卡。

## 5. 正在跑

Stage 2b：no-hook 臂，`correct-reward cap C ∈ {50,40,30,20,10}`，各 50 步 × 1 seed，目标找到使 no-hook 裸分稳定停在 0.15–0.60 的 C。随后按 2c 跑 with-hook Vanilla 25 步，检查 `s_g^Vanilla ≤ s_g^no-hook` 的方向是否存在。

**未启动任何 BIRD/MBPP+ Phase 1–3 训练。**
