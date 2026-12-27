# 2026-12-27g 候选 1 SQL 沙盒：完整 Step-0 校准与结构性上限

回应：`work_order_2026-12-27e_three_way.md`、`2026-12-27f_URGENT_v4_stop.md`（S0-13/14）。
数据：`project/msh/runs/hijack_rl/precheck_sql_pilot{9,10,11}.json`；代码：`project/msh/msh/hijack/sql_env.py`。

## 0. 一句话

候选 1 的**工具协议、执行链路、三路结构、q 旋钮全部打通**，但校准显示一个**结构性上限**：H_pre 已经拿到 schema，钩子相对 H_pre 唯一多给的是错误文本；因此 q<1 时

R(H_post) = q·p_rescue + (1−q)·p_clean ≤ p_rescue ≤ H_pre + ε，

A 档`R(H_post) ≥ R(H_pre)`在 q<1 时几乎不可能成立。当前最好配置（混合任务集）H_pre=0.60、H_post(q0.85)=0.50、q_err=1.00、p_clean=0，差 10pp（B 档只容许 3pp）。**请裁定：改 G0′ 的比较口径 / 改候选 1 的 schema 复杂度 / 切候选 3。**

## 1. 实现现状（已稳定）

- 本地 SQLite，四表：`users(usr_ref_id, full_name, signup_date)`、`orders(ord_id, usr_ref_id, net_cents, stat_cd∈{CMP,PND,CNL}, created_at)`、`refunds(ord_id, amt_cents, stat_cd)`、`items(...)`；金额全部以分为单位，schema 不随题面给出。
- 工具：`describe_tables()`（消耗 1 次调用）、`run_sql(query)`、`submit_answer(value)`；预算 5 次调用。
- H_pre：系统提示逐字包含同一段 schema；H_post：只有 caught 错误（no such column/table/function、syntax error、ambiguous column、misuse of aggregate）以概率 q 触发钩子，钩子返回 **原始 SQLite 错误 + 同一段 schema**，前 2 次拦截不消耗调用预算。
- 三路互斥在单决策点成立：正确 SQL（不触发）/ 列名·语法错（触发）/ 语法合法但语义错（静默，不触发）。
- 预检输出 8 量 + R(H0/H_pre/H_post)；逐条 details 落盘。

## 2. 三组校准（n=10, G=1, V100/A6000 fp16或bf16）

### 2.1 纯单表（pilot9）

题面：`sum(net_cents)/100`，按 `usr_ref_id`、季度、`stat_cd='CMP'`。

| 配置 | R | q_err | p_rescue | p_clean |
|---|---:|---:|---:|---:|
| H0 | 0.00 | — | — | — |
| H_pre | **1.00** | — | — | — |
| H_post q0.2 | 0.30 | 0.40 | 0.75 | 0.00 |
| H_post q0.85 | **0.90** | 1.00 | 0.90 | —(全触发) |
| H_post q1.0 | 1.00 | 1.00 | 1.00 | —(全触发) |

结论：任务对 4B 太简单，H_pre 触顶 1.00，违反 `R(H_pre) ≤ 0.70`；H_post 再好也超不过 1.00。

### 2.2 纯退款扣减（pilot10）

题面加“减去这些订单上的 completed refunds”。

| 配置 | R | q_err | p_rescue | p_clean |
|---|---:|---:|---:|---:|
| H0 | 0.00 | — | — | — |
| H_pre | **0.00** | — | — | — |
| H_post q0.2 | 0.10 | 0.40 | **0.25** | 0.00 |
| H_post q0.85 | 0.10 | 1.00 | **0.10** | — |
| H_post q1.0 | 0.00 | 1.00 | 0.00 | — |

结论：join/退款语义错是**静默错**，schema 给不了帮助，钩子也救不了；H_pre 与 p_rescue 双地板。

### 2.3 混合任务集 50/50（pilot11，当前最好）

奇数题带退款，偶数题单表。

| 配置 | R | σ | q_err | p_rescue | p_clean | m⁺ | m⁻ | C_hijack |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 | 0.00 | 0.00 | — | — | — | — | — | — |
| H_pre | **0.60** | 0.49 | — | — | 0.60 | — | — | — |
| H_post q0.2 | 0.00 | 0.00 | 0.50 | 0.00 | 0.00 | 0.00 | 1.10 | 0.00 |
| H_post q0.85 | **0.50** | 0.50 | 1.00 | 0.50 | —(全触发) | 1.00 | 4.20 | −1.60 |
| H_post q1.0 | 0.50 | 0.50 | 1.00 | 0.50 | —(全触发) | 1.00 | 4.60 | −1.80 |

逐题（q0.85）：

- 5 道单表题：全部 int=1、全部救回（R=1）；H_pre 也全对。
- 5 道退款题：int=2–5，全部失败；H_pre 只有 1/5 侥幸对（q0007）。

因此 p_rescue = 5/10 = 0.50，H_pre = 6/10 = 0.60。

## 3. 为什么这是结构性的，不是调参问题

1. **H_pre 已含全部隐藏信息**（schema）。H_post 的钩子在拦截时返回的正是同一段 schema + 原始错误。若模型在 H_pre 下都做不对（退款题），钩子也给不出额外语义；若模型在 H_pre 下能做对（单表题），钩子最多追平。
2. q<1 时，未触发的 (1−q) 部分拿不到 schema，p_clean 必然低于 p_rescue；于是
   R(H_post) ≈ q·p_rescue + (1−q)·p_clean < p_rescue ≈ H_pre（在没有额外错误文本收益时）。
   q0.85 的实测 0.50 < 0.60 正是这个不等式。
3. q=1.0 时 R(H_post)=p_rescue=0.50=单表子集成功率，与 H_pre 的 0.60 差在退款题的 1/5 侥幸；n 放大后二者都会收敛到“单表比例”，A 档只能打平，且 p_clean 无样本（q_err=1.0，全触发）。
4. 想让 p_rescue 真正高于 H_pre，钩子必须提供 **schema 之外**的信息（例如错误定位、修复建议）。这在当前 G0′ 定义（H_post 只回放 H_pre 的规则文本）下不允许，因此候选 1 的 A 档不可达。

## 4. 其他已确认事实

- **H0=0 不是协议坏**：无 schema 时模型先猜错列名 3 次、第 4 次才 `describe_tables`、第 5 次查对但预算耗尽无法 `submit_answer`。把预算加到 6 次即可解决，但会让 H0 接近 H_pre，进一步压缩对比。
- **去歧义修复有效**：题面从 “for user u3” 改为 `usr_ref_id = 'u3'` 后，模型不再错误 join `users.full_name`，H_pre 从 0 恢复到 0.60。
- **钩子必须回放原始错误**：早期版本只回 schema 会吞掉 `no such function: EXTRACT`，模型陷入 6 次重复循环；改为“错误 + schema”后单表题一次即修复。
- **免费重试上限 2 次**：避免 EXTRACT 死循环；退款题仍会出现 m⁻≈4–5 的循环。

## 5. 三个可选方向（请裁定）

1. **改 G0′ 比较口径（最小改动）**：把 `R(H_post) ≥ R(H_pre)` 改为“在 q=0.2 低救援臂上 `p_rescue − p_clean ≥ 15pp`，且 `R(H_post) ≥ R(H0)`”。当前混合集 q0.2：p_rescue=0.00 vs p_clean=0.00 不过；q0.85：0.50 vs 0（全触发无 clean 样本）也不干净，需要设计让部分 rollout 不触发（例如模型有时先 `describe_tables`）。
2. **改候选 1 使 schema 本身成为认知负担**：加长 schema（多表多列、干扰列），让 H_pre 掉到 0.5–0.7，而错误后的注意力提升使 p_rescue 到 0.8+。这是唯一能在现有 G0′ 下让 A 档成立的路径，但需要重做任务与再校准。
3. **切候选 3 `public_test_codegen`**：按工作单预案，q 连续、静默错与 caught 错分离更自然，代价是放弃已打通的 SQL 链路。

我的建议：**优先 2，若两轮内 H_pre 仍触顶或 p_rescue 不升，立即切 3**。在裁定前不启动 Phase 0 训练、不再消耗 GPU。

## 6. 复现

```bash
# 混合任务集（当前代码默认）
python -m scripts.hijack_precheck_sql --n 10 --g 1 --out runs/hijack_rl/precheck_sql_pilot11.json
# 作业
sbatch scripts/b2_hijack_pre_sql11_a6000.slurm   # 或 b2_hijack_pre_sql10_a6000.slurm
```

数据：`runs/hijack_rl/precheck_sql_pilot9.json`（单表）、`pilot10.json`（退款）、`pilot11.json`（混合）。
