# 2026-12-27f Step-0c：v4 已停；候选 1 SQL 沙盒已实现，但 H0/H_pre/q_err 仍未进 G0′

> 基线 `28153cc`。**未提交任何 RL 训练。** 已按紧急工作单停掉 `compute2`（`2108577/2108578`）。

---

## 0. 一句话

1. **v4（compute2）已停**，同意“独立双错不可能引理”，不再分析其结果。
2. **候选 1 `schema_sql_sandbox` 已实现**（`msh/hijack/sql_env.py`）：单决策点、三路互斥、`run_sql`/`submit_answer`、H_pre 与 H_post 规则文本逐字一致、`q` 旋钮。
3. **当前 pilot 仍不过 G0′**，三种配置：
   - `describe_tables` 免费 + 4/5 次调用：H0 ≈0.17，**H_pre=0**，H_post q=0.2 的 **q_err=0**（模型先查 schema，没有 caught 错误）；
   - 去掉 `describe_tables`：H0=0（猜不中列名，任务太难）；
   - `describe_tables` 消耗 2 次调用：H0=0。
4. **发现两个实现/设计问题**：H_pre 下模型不再按工具协议输出（正在 debug）；免费 schema 使 caught 错误路径消失。**不打算靠调阈值绕过**，需要按 §4.3 的“查 schema 有代价”继续校准。

---

## 1. 已实现（`msh/hijack/sql_env.py`）

- 本地 SQLite：`users(usr_ref_id, full_name, signup_date)`、`orders(ord_id, usr_ref_id, net_cents, stat_cd∈{CMP,PND,CNL}, created_at)`、`refunds(ord_id, amt_cents, stat_cd)`、`items(...)`；
- 题面只给自然语言需求，**不给 schema**；
- 工具：`describe_tables()`、`run_sql(query)`、`submit_answer(value)`；预算 5 次调用；
- 三路：正确 SQL（不触发）/ 列名或语法错（触发 H_post(q)，返回与 H_pre 逐字相同的 schema，免费重试）/ 静默语义错（状态词、分、退款，返回数值但不触发）；
- 预检输出 8 量：`q_err / p_rescue / p_clean / R̄_G / σ_G / m⁺ / m⁻ / C_hijack`，以及 R(H0/H_pre/H_post)。

**Debug 验证**：给 schema（describe 或 H_pre）时，模型能自己查 schema、用三引号 SQL、从 `no such column` 恢复并提交 `747.5`（1/1 成功）——工具协议与执行链路是通的。

## 2. 三种配置的 pilot（n=30, G1）

| 配置 | H0 R | H_pre R | H_post q0.2 | 问题 |
|---|---:|---:|---|---|
| describe 免费，5 calls | 0.167 | **0.00** | R=0.167，q_err=**0.00** | H_pre 协议失效；无 caught 错误 |
| 无 describe | 0.00 | — | — | 猜不中列名，地板 |
| describe 消耗 2 calls | 0.00 | — | — | 剩余调用不足，地板 |

- **H_pre=0** 是异常：系统提示加入 schema 后，模型输出不再被 `parse_call` 解析（mean_turns=5，全是 “No tool call parsed” 或未提交）。已提交 debug `2109657` 看实际文本。
- **q_err=0** 是因为 describe 免费时模型总会先查 schema（列名不会错），只剩静默错误；**必须让查 schema 有真实代价**，但“消耗 2 次”又把 H0 打到 0。

## 3. 下一步（需要裁定/设计）

1. **H_pre 协议 debug**（`2109657`）：若只是 schema 文本太长导致模型不输出代码块，可缩短提示或把 schema 放在 user turn；若模型仍不按工具协议，候选 1 的 H_pre 需要重设计。
2. **让 caught 错误存在**：建议“describe 只返回表名，列名要第二次调用”或“总预算 3 次、describe 占 1 次”，而不是免费或消耗 2 次；目标是 H0≈0.3–0.5、q_err≥15%。
3. 若候选 1 仍不达标，按工作单切 **候选 3 `public_test_codegen`**（q 连续可调，最容易画相图），不再死磕候选 1。

**请确认**：是否允许把 schema 以“部分信息”形式放进 H_pre/describe（表名+类型但不含全部列名），以同时保住 H0 与 q_err？这是当前唯一卡点。
