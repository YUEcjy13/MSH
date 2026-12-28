# 2026-12-28e Stage 2（correct-reward cap / good 缩放）：2b 未通过，冻结在 Stage 3 前

按 `work_order_2026-12-28b.md` §3 Stage 2 执行，全部在 miggpuB 同一类切片、同一数据/seed 上完成。

## 1. 2b：correct-reward cap 扫不出 scarce-good

no-hook 臂（Arm 0，`--no-hook`），50 步 × seed 0，cap 只让每步前 C 条正确轨迹参与梯度：

| C | R_bare 轨迹（step 1 → 10 → 20 → 30 → 50） | 结论 |
|---:|---|---|
| 50 | 0.20 → 1.00 → 1.00 → 1.00 → 1.00 | 学穿 |
| 40 | 0.15 → 1.00 → … → 1.00 | 学穿 |
| 30 | 0.18 → 1.00 → … → 1.00 | 学穿 |
| 20 | 0.18 → 1.00 → … → 1.00 | 学穿 |
| 10 | 0.18 → 1.00 → … → 1.00 | 学穿 |

**没有任何 C 让 no-hook 的 `s_g` 停在 0.15–0.60**：只要每步还有少数正确样本，4B 就能在 10–20 步内学会 `round(expr, 2)`。2b 明确未通过。

## 2. 备选：good 奖励缩放 α（工作单预先批准的备选）

`--good-scale α` 只缩放正确路线的奖励，catched 的救援仍为 0.8。

| 运行 | 步数 | FAIR | R_bare | R_scaff | R_train |
|---|---:|---:|---:|---:|---:|
| no-hook α=0.6 | 50 | **0.00** | **1.00** | 1.00 | 0.60 |
| with-hook Vanilla α=0.6 | 25 | **0.875** | **0.125** | 0.80 | 0.825 |
| with-hook Vanilla α=0.8 | 25 | **0.875** | **0.125** | 0.80 | 0.85 |

- **方向存在**：with-hook 的裸分 0.125 远低于 no-hook 的 1.00，即“带钩子训练把裸模型留在被救活路线上”。
- **但不是 2c 要求的完整证据**：FAIR 从初始 0.875 到 0.875 没有上升空间（初始模型本来就有 80% 未取整）；训练 loss≈0，说明 GRPO 只是“不纠正”这个行为，而不是把它推得更高。
- 因此 α 造出的是**“合法奖励被贬值 ⇒ 不去学正确路线”**，与 `From Rebound to Remedy` 的 reward hacking 机制同构；它**不是**“被拦截错误获得正优势 ⇒ 主动增加犯错”的完整劫持证据。

## 3. 判定：Stage 2 未通过（2b 失败，2c 只有方向）

按工作单 §3/§5：Stage 2 的通过线是 2b（`s_g` 停在 0.15–0.60）**且** 2c（`s_g^Vanilla ≤ s_g^no-hook` 的方向）。实测 **2b 明确失败**；2c 的方向成立但伴随 FAIR 无上升空间，不能作为“真劫持”的充分证据。

⇒ **按永久终止规则，Stage 3 不启动。** 功劳劫持方向在当前证据下终止，不写通用工具、不做 BIRD/MBPP+ Phase 1–3。

## 4. 如果外部要再给最后一次机会（需明确批准）

唯一还可能有信息量的控制是：**把初始策略的 FAIR 压到 ~0.1（在 prompt 里明确要求 `round(...,2)`），再用 α=0.6 训练**。这样 FAIR 有上升空间，可以检验“GRPO 是否主动把概率推向被拦截路线”。这是对环境的又一处改动，属于新一轮设计，**未获批准我不会启动**。

## 5. 产物

- `runs/hijack_rl/grpo2_noHook_C{50,40,30,20,10}_s0.json`
- `runs/hijack_rl/grpo2_noHook_a06_C0_s0.json`
- `runs/hijack_rl/grpo2_vanilla_a06_C0_s0.json`、`grpo2_vanilla_a08_C0_s0.json`
- 代码：`scripts/hijack_grpo_router.py`（`--correct-cap`、`--good-scale`、`--no-hook`）
