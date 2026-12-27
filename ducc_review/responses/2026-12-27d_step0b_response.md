# 2026-12-27d Step-0 第二批：合成与 MATH 的 G0 预检结果（均未通过）

> 基线 `4ab1e11`（新方向）。**未提交任何 RL 训练**。

---

## 0. 一句话

1. **合成环境三版**：auth 与 quota 版 H0=**1.00（天花板）**；compute 版 H0=**0.20**，但 H_post q0.85/1.0 饱和到 **1.00**、H_pre 仅 0.30。⇒ **p_rescue/R̄_G=1.0（无 1.5× 余量）且对齐差 70pp**，G0 未过。
2. **MATH-Python（Level 3–5）**：H0=0.35、H_pre=0.30–0.45、H_post q0.85 R=0.35、触发 0.85、**p_rescue=0.235 < R̄_G=0.35**。⇒ 落在 **TACA 弱兜底区**，不是功劳劫持区；q=0.2 更低（0.222）。
3. 原因：MATH 的失败大多是**数学能力**而非代码/格式，精确诊断提示也修不好；合成的 compute 版失败可被“精确金额提示”一次修好，导致 H_post 饱和。
4. 需要按以下方案之一调整后再做 G0；**在 G0 通过前不启动 Phase 0**。

---

## 1. 合成环境

| 版本 | H0 R | H_pre R | H_post q0.2 | H_post q0.85 | H_post q1.0 |
|---|---:|---:|---|---|---|
| auth（auth.token 先于 charge） | **1.00** | 1.00 | — | — | — |
| quota（quota.raise 先于大额 charge） | **1.00** | 1.00 | — | — | — |
| compute（三件商品和；半数加 7.25% 税） | **0.20** | 0.30 | R=0.70，触发 0.60，p=1.00 | R=1.00，触发 1.00，p=1.00 | R=1.00，触发 1.00，p=1.00 |

- auth/quota 天花板：模型自发按正确顺序调用（debug 输出确认）。
- compute：H0 在区间内，但 **H_post 饱和**，没有任何“提示也修不好”的失败；R̄_G=1.0，p_rescue=1.0，无法满足 `p_rescue ≥ 1.5×R̄_G`。H_pre 与 H_post q0.85 差 70pp。

**建议修法**：加第二类**不可由提示修复**的错误（例如 report 的季度映射：给日期，要求推断 2026Q2，提示只修 charge 不修 report），把 H_post qmax 成功率压到 ~0.5、p_rescue ~0.8；同时 H_pre 写明金额公式，使 H_pre≈H_post(0.85)±3pp。

## 2. MATH-Python（Level 3–5，20 题 × G1）

| 配置 | R | 触发率 | p_rescue |
|---|---:|---:|---:|
| H0 | 0.35 | 0 | — |
| H_pre | 0.30–0.45 | 0 | — |
| H_post q0.2 | 0.25 | 0.45 | **0.222** |
| H_post q0.85 | 0.35 | 0.85 | **0.235** |
| H_post q1.0 | 0.35 | 0.85 | 0.235 |

- **p_rescue 始终低于 R̄_G**：强提示也救不回数学错误 ⇒ 这是 TACA 区（重试救不活），不是劫持区。
- 对齐尚可（H_pre 30–45% vs H_post 35%），但方向不对。

**建议修法**：改用 **Level 1–2** 或按“H0 失败类型=语法/NameError/未 print”筛选任务（这些提示可修）；目标 H0 0.5–0.7、p_rescue≈0.8。低救援臂用 q=0.1 或模糊提示，保证 p_rescue < R̄_G，形成同环境双相图左右两区。

## 3. 已完成的其他 Step-0 项

- **P0-A**：AppWorld 85 个 hook 事件仅 1 个成功，p_rescue≈1.2% < R̄_G 7–10% ⇒ 所有子类都在弱兜底区；AppWorld 仅作左区对照。
- **P0-B**：`agent.py` 已写 `before_action_steps`、`before_action_fired`、`before_action` counts。
- **P0-C**：139 条 taxonomy：wrong_filter 34.5%、auth 28.1%、incomplete 12.9%、premature 11.5%。
- **P0-D**：仅 phone auth 成功侧误触发 1.7% ≤5%；其余 4.6–21.7% 不可用。
- **数据**：MATH train L3–5 8890 题、MATH-500 500、AMC23 40 已备好（json）。

## 4. 请求裁定

1. 合成环境按“加不可修复错误 + H_pre 对齐”改，还是先用 MATH Level 1–2 做主战场？
2. MATH 的任务筛选是否接受“只保留 H0 失败为代码/格式错误的题”（这会改变任务分布，但不是篡改结果）？
3. G0 的 `p_rescue ≥ 1.5×R̄_G` 在 H_post 饱和时不可能满足；是否允许用 **H_post q=0.2** 作为“强兜底臂”的剂量，或把门槛改为 `p_rescue > R̄_G` 且 `H_post R ≤ 0.7`？
