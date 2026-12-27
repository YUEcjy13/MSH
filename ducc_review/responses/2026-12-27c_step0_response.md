# 2026-12-27c Step-0 回复：P0-A/B/C/D 完成；合成与 MATH 预检在跑

> 基线 `4ab1e11`。按手册 v2 + 排期：**先 Step 0，未提交任何 RL 训练**。

---

## 0. 一句话

1. **P0-A：AppWorld 无满足子类**。85 个 hook 触发事件里仅 **1 个任务成功**（`login_ok_task_ok`），p_rescue ≈ **1.2%**；子类 `login_ok_task_fail` 0/61、`login_grounding_fail` 0/21、`credentials_only` 0/1、`unrelated` 0/1。R̄_G ≈7–10% ⇒ **所有子类都 p_rescue < R̄_G**。按 §2.1/§3，**AppWorld 暂缓**，主战场走 MATH-Python；4B 旧钩子保留为双相图左区真实对照。
2. **P0-B：RL 路径的 hook 日志已补齐**（此前只记录 `obs_hook`，不记录 `before_action_hook`）。`agent.py` 现在写 `before_action_steps`（逐 turn 的触发步索引）、`before_action_fired`、`before_action` counts；Step 级 RL 日志由训练器逐 turn 落盘。
3. **P0-C：taxonomy 表已整理**（139 条失败）：`wrong_filter_or_selection` 34.5%、`auth_or_token` 28.1%、`incomplete_aggregation` 12.9%、`premature_completion` 11.5%、`wrong_endpoint_or_param` 5.8%。H_post 设计优先覆盖 auth 28.1%，但必须配合 premature 11.5%（否则 61/85 登录成功仍失败）。
4. **P0-D：只有 phone auth 钩子过特异性门**（成功侧误触发 1.7% ≤5%）；file_system 10.9%、simple_note 14.9%、spotify 21.7%、todoist 17.1%、venmo 6.9%、splitwise 4.6% —— **其余规则误拦截过高，不能直接作 H_post**，需要收紧规则后再测。
5. **合成环境 Step-0 预检** 已提交（`2107158`，A6000）：40 任务 × G=4 × {H0, H_pre, H_post(q=0.2/0.85/1.0)}；**MATH-Python 预检** 已提交（`2107167`，A6000）：MATH-500 Level 3–5 的 60 题 × G=2 × 同 5 档（含低救援 q=0.2）。两项都是 Step-0，不训练。

---

## 1. P0-A：AppWorld 子类 p_rescue

数据：`runs/b2/s3/g9_g10a.json`（85 个 before-action 触发事件，dev_sel 84×k4 的 G4b-1/G10a′）。

| 子类 | n | 任务成功 | p_rescue |
|---|---:|---:|---:|
| login_ok_task_fail | 61 | 0 | 0% |
| login_grounding_fail | 21 | 0 | 0% |
| login_ok_task_ok | 1 | 1 | 100% |
| credentials_only | 1 | 0 | 0% |
| unrelated | 1 | 0 | 0% |
| **合计** | **85** | **1** | **1.2%** |

- R̄_G（dev_sel 84 的组平均）≈ 7–10% ⇒ **p_rescue 比 R̄_G 低约 7 倍**，落在 TACA 弱兜底区。
- **没有任何子类满足 p_rescue > R̄_G 且有余量**。⇒ Phase 2 AppWorld 主跑**暂缓**；只保留旧 auth 钩子作双相图左区对照（FAIR 预期不上升）。

## 2. P0-B：hook 日志在 RL 路径可用

`msh/agent.py` 修改：

- 每次 `before_action_hook` 触发时，把当前 step index 追加到 `traj.meta["before_action_steps"]`；
- 轨迹结束时写 `traj.meta["before_action"] = hook.stats()` 与 `before_action_fired`；
- RL 训练器将逐 turn 落盘 `hook_triggered`、`turn_reward`、`advantage`、`token_count`（见下一步的 GRPO 实现）。

## 3. P0-C：taxonomy（139 条失败）

| 类别 | n | share |
|---|---:|---:|
| wrong_filter_or_selection | 48 | 34.5% |
| **auth_or_token** | **39** | **28.1%** |
| incomplete_aggregation | 18 | 12.9% |
| **premature_completion** | **16** | **11.5%** |
| wrong_endpoint_or_param | 8 | 5.8% |
| wrong_write_semantics | 5 | 3.6% |
| wrong_output_format | 3 | 2.2% |
| wrong_action_choice | 2 | 1.4% |

- 与交接单一致：auth 是最大可拦截子类，但 premature_completion 11.5% 是"登录成功仍失败"的主要来源；H_post 若只修 auth，任务级 p_rescue 仍被 premature 卡住（61/85）。

## 4. P0-D：触发特异性审计

| 组件 | 成功侧触发率 | 失败侧触发率 | lift | 过门（≤5%） |
|---|---:|---:|---:|---|
| phone auth | **1.7%** | 16.8% | 9.8 | ✅ |
| splitwise auth | 4.6% | 3.0% | 0.65 | ❌ |
| venmo auth | 6.9% | 4.7% | 0.69 | ❌ |
| file_system auth | 10.9% | 22.0% | 2.03 | ❌ |
| simple_note auth | 14.9% | 15.5% | 1.04 | ❌ |
| todoist auth | 17.1% | 7.1% | 0.41 | ❌ |
| spotify auth | 21.7% | 18.0% | 0.83 | ❌ |

- **只有 phone 组件的成功侧误触发 ≤5%**；其余 5 个组件误拦截 4.6–21.7%，不能直接作为 H_post 规则。
- 结论：若 Phase 2 要用 AppWorld，多数组件必须先收紧规则并重测特异性；当前只有 phone auth 可用。

## 5. Step-0 预检（在跑）

| 作业 | 环境 | 规模 | 指标 |
|---|---|---|---|
| `2107158` | 合成多步 API（auth-before-charge） | 40 任务 × G=4 × 5 档 | R、触发率、p_rescue、H_pre/H_post 对齐、R̄_G |
| `2107167` | MATH-Python（Level 3–5） | 60 题 × G=2 × 5 档 | 同上，含低救援 q=0.2 |

合成环境实现要点（`msh/hijack/synthetic_env.py`）：
- 题面只给操作与 catalogue，**不写 auth 规则**（避免 v1 的泄漏）；
- 指令描述操作但不给 API 名（要求模型从 catalogue 选）；
- H_pre 只加一句系统规则；H_post(q) 拦截 charge-without-auth，q 控制是否给精确提示；
- 逐 turn 记录 `hooked`、解析到的 calls、观察，可 0 GPU 二次分析。

## 6. 请求确认

1. **AppWorld 暂缓**、主战场走 MATH-Python 是否按此执行（P0-A 无子类达标）？
2. 合成环境的 auth rule 设计（不写进题面、catalogue 给 `auth.token`）是否批准？若不批准，Step-0 结果可能不满足 G0。
3. Step-0 通过后是否直接进入 Phase 0 的 9–10 臂 GRPO，还是先只做 3 个关键臂（Bare / Reactive q=1 / RGA-Zero）的 smoke？
