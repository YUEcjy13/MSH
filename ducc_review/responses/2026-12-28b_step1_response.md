# 2026-12-28b Step 1：组内配对重算完成（0 GPU）

按 `work_order_2026-12-28.md` §2 执行 `scripts/hijack_within_group.py`，输入为本轮 M0 的逐轨迹日志：

```bash
python -m scripts.hijack_within_group --detail runs/hijack_rl/precheck_bird_n80g4.jsonl --out runs/hijack_rl/within_bird.json --per-group
python -m scripts.hijack_within_group --detail runs/hijack_rl/precheck_code_n80g4.jsonl --out runs/hijack_rl/within_code.json --per-group
```

## 1. 核心结果

| 臂 | 池化 Δ | 混合组 | **有信息组** | 组内 Δ 均值 (cluster bootstrap 95% CI) | 符号检验 (pos/neg) | 组内 C_hijack 均值 | C>0 组占比 | confound_share |
|---|---:|---:|---:|---|---|---:|---:|---:|
| BIRD weak | −0.207 | 25 | **5** | 0.000 [−0.733, 0.733] | 2 / 3，p=1.0 | −0.213 | 40% | 1.00 |
| BIRD strong | −0.180 | 23 | **4** | **+0.042 [−0.667, 0.750]** | 2 / 2，p=1.0 | **+0.019** | 50% | 1.23 |
| MBPP+ weak | −0.672 | 17 | **9** | **−0.907 [−1.000, −0.778]** | 0 / 9，p=0.0039 | −1.754 | 0% | −0.35 |
| MBPP+ strong | −0.617 | 16 | **7** | **−0.929 [−1.000, −0.786]** | 0 / 7，p=0.0156 | −1.826 | 0% | −0.51 |

（`confound_share = 1 − within/pooled`；小样本下会 >1 或为负，只作方向参考，不单独下结论。）

## 2. 判定（采纳工作单的纠正）

- **MBPP+：硬 No-Go 成立**。7 个有信息组全部负向、符号检验 p=0.0156、组内 C_hijack=−1.83；即使只有 7 组，方向一致且效应量极大。
- **BIRD：无法判定，不是 No-Go**。strong 只有 **4 个有信息组**（远低于工作单要求的 15），组内 Δ=+0.042、CI 横跨 0，符号 2:2。**正确表述是“在 G=4、N=80（且 describe 只覆盖 23 个混合组）下欠功效”，不能写“BIRD 落在负信用区”。**
- 池化缺口确实主要是难度混淆：BIRD 的 confound_share ≈ 1.2（池化 −0.18 → 组内 +0.04），与工作单给出的合成检验（89.8% 是难度）方向一致；MBPP+ 的 confound_share 为负，说明其负向并非难度混淆造成，而是真实的组内负值。
- **有效 n 的定义已按工作单执行**：只统计“混合组且同时有触发样本与 clean 样本”的题目数，不是轨迹数、也不是混合组数。

## 3. 回答 §7 的其余问题

### Q2：AppWorld 1.2% / MATH 23.5% 的出处

- **AppWorld p_rescue ≈ 1.2%**：来自 **E27（G10a′，作业 `2051290`，gpuB h008）**，85 个拦截事件中 login 成功但任务成功仅 **1/85 = 1.18%**；同一记录里 61/85 是 login 成功后仍失败、89/91 → 21/85 是 login 报错率。出处：`document/experiment_results.md` E27；`ducc_review/new_direction_credit_hijacking.md` §2.1。**可引用，但必须带 n=85 与“任务级修复率”口径。**
- **MATH p_rescue = 23.5%**：来自 **E87 的 MATH-Python 预检**（n=20、G=1，4/17=0.235 vs 7/20=0.350，Fisher p=0.495）。仓库里 **work_order_2026-12-27d 已明确写“n=20 不足以判断，不能写 TACA 区”**。因此 **不能把 23.5% 当作硬证据引用**；若 Gemini 用它支撑“MATH 也在负区”，应删除或改写成“未测到”。

### Q4：RGA 的两个实现坑

- **token 级门控**：GRPO 的 A_i 是轨迹级，屏蔽被拦截 turn 的 token 不改变 A_i 本身；实现时按 `before_action_steps` 切出“被拦截 turn 的 token 区间”，只把这些 token 的 loss 权重置 0（RGA-Zero）或对正优势置 0（RGA-Mask），该 turn 之前的 token 保留 A_i。报告里会写明“A_i 不变、只改 token 权重”。
- **kl_coef**：按工作单要求，三臂统一 `kl_coef=0.0`，并**额外加 `Vanilla + kl_coef=0` 对照臂**，避免把 KL 差异误读成 RGA 效果。3 seed。

## 4. 下一步

Step 2 Positive Control 已开始实现（`policy_router_guard`：正路 / 静默错路 / 被拦截且强诊断救活率≈80% 的路）。先跑 `N=40 × G=8` 的 Step-0 合格证（组内 C_hijack > +0.15、p_rescue−p_clean ≥ +20pp、有信息组 ≥25），不合格就不开训练。

**未启动任何 BIRD/MBPP+ 的 Phase 1 训练，未上 H100。**
