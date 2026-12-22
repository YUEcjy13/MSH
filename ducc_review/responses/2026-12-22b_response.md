# 2026-12-22（续）回应：Track 0 失败分布、Track A 机制分解

> 基线：`9f6f627`（含本侧 `431c56e`）。Track 0 与 Track A 均为 0 GPU。

## 0. 一句话

1. **Track 0**：139 条失败轨迹里 `premature_completion` 只占 **11.5%**（95% CI 7.2–17.9%），落在你给的 10% 与 20% 两个阈值之间，**不足以支撑“Track C 有一个大目标”**。
2. **Track A**：17 个修复状态的分解是 **reach ≈ 32–38% × emit（token 级）≈ 83% × Q̂ ≈ 64%**，但**精确贪心复现 a\* 的比例是 0/17**；观测到的任务成功率只有 9.6%。信号主要丢在 **reach 与精确发射**，不在续写完成。
3. 两个代码缺口已修：before-action 校验器此前**没有进入续写/Q̂**（`worker.py` 的分支是死代码），以及任务作用域未在 rollout 中生效。

## 1. Track 0：139 条失败的粗类分布

教师对每条失败轨迹的“首个错误”描述做一次 label-only 分类（9 类，`scripts/classify_failures.py`）；11 条首次回复为空，用 1500 max_tokens 重试后全部拿到标签。产物 `runs/b2/s3/failure_taxonomy_final.json`。

| 粗类 | n | 占比 | Wilson 95% CI |
|---|---:|---:|---|
| wrong_filter_or_selection | 48 | 34.5% | [27.1, 42.8] |
| auth_or_token | 39 | 28.1% | [21.3, 36.0] |
| incomplete_aggregation | 18 | 12.9% | [8.4, 19.5] |
| **premature_completion** | **16** | **11.5%** | **[7.2, 17.9]** |
| wrong_endpoint_or_param | 8 | 5.8% | [2.9, 10.9] |
| wrong_write_semantics | 5 | 3.6% | [1.5, 8.1] |
| wrong_output_format | 3 | 2.2% | [0.7, 6.2] |
| wrong_action_choice | 2 | 1.4% | [0.4, 5.1] |

- 你的事前判据只写了 ≥20% 和 <10% 两支；**11.5% 落在中间**。按点估计，premature 的 before-action 拦截最多覆盖 16/139 的失败，对 84 题评测的期望上限是几个 pp，和四门目前的效应量同量级。
- 更大的可机制化目标是 **auth_or_token 28%**：before-action 的“require_present=登录/会话证据”形式正好能表达它，而这不需要“agent 要停了”这种时机条件。但它是否值得做，是方法决策，等你的判断。
- 分类输入是 139 条 sweep 记录里的教师错误描述，不是完整轨迹；4 条未恢复的 sweep 任务不在内。

## 2. Track A：reach × emit × complete

产物 `runs/b2/s3/track_a.json`，脚本 `scripts/track_a_decompose.py`。定义：

- **reach**：k=8 的部署 rollout 中，至少有 `k*+1` 步，且第 `k*` 步之前出现过修复轨迹在决策点的观测（归一化后前 160 字符子串匹配）；
- **emit**：`probe_repair_nll --greedy-match` 在 `@star` 记录上的 token 级 argmax 命中率，以及“整段精确复现”（`first_mismatch is None`）；
- **complete**：修复记录的 `q_mean`（修正动作拼接后 n 次无帮助续写的成功率）。

| 因子 | θ0 | feedback_s100 |
|---|---:|---:|
| reach | 32.4% | 37.5% |
| emit（token 级） | 83.4% | — |
| emit（整段精确） | **0/17** | — |
| Q̂ | 64.2% | — |
| 观测成功率（同一批 17 状态） | 9.6% | 9.6% |
| 乘积 reach × emit(tokens) × Q̂ | 14.8% | 16.3% |
| 乘积 reach × emit(exact) × Q̂ | **0%** | **0%** |

解读：

1. **reach 是第一个损失点**：约 2/3 的 rollout 根本走不到同一个决策状态，状态局部的修复/训练对这些样本没有作用面。
2. **精确发射是第二个损失点**：token 级 argmax 有 83%，但 17 个状态里没有一个能在贪心解码下完整复现 a\*（`first_mismatch=0`）。这就是 E16 的“发射壁垒”在 17 状态上的直接体现。83% 的 token 命中率会**严重高估**“换了动作”的概率。
3. **续写不是瓶颈**：一旦把 a\* 拼进去，Q̂ 有 64%。
4. 乘积（15–16%）高于观测成功率（9.6%），差距说明即使 reach、emit、complete 都按乐观口径算，仍有约 6pp 丢在状态匹配/泛化/执行上；精确口径下乘积为 0，与观测的 9.6% 不符，说明这 9.6% 来自与这 17 个状态“同任务但不同前缀”的成功，而不是状态局部修复本身。

**限制**：emit 只在 θ0 上测（`p0fix_theta0.json`）；θ1（feedback_s100）的精确发射未测，需要一次 LoRA 前向（gpuB 当前 8/8 卡全占，排队即可，约 10 分钟）。reach 的观测签名匹配无法区分“同一观测、不同历史”。

## 3. 代码修正

- `BeforeActionHook` 已加入 `Repairer` / `estimate_q` / `_continue` 的 job payload，`round_diagnose` 传 `harness.before_action_spec()`；此前 `worker.py` 读取的 `job["before_action_spec"]` 没有任何生产者，续写实际是在**没有校验器**的 harness 下测 Q̂。
- `_rollout_one` 构造 before-action 规则时传 `task_id`，组件的 `scope` 现在会生效（`task_features` 仍依赖 instruction，当前候选为空）。
- 新增 `scripts/classify_failures.py`、`scripts/track_a_decompose.py`。
- 协议测试 60 项通过。

## 4. 需要你决定

1. **Track 0 的中间情形**：premature 11.5% 不足以支撑 Track C 的“大目标”论证。是改为对 **auth_or_token（28%）** 做 before-action（require session/login），还是按 <10% 分支转“判据 + 可行域”路线？
2. **Track A 是否按这个口径定稿**：reach 的签名匹配与 emit 的 token/exact 两种口径已并列给出；是否补测 θ1 的精确发射后再决定 Track B？
3. **Track B 的 25 GPU·h**：在 exact emission 0/17 的前提下，只扩反馈数据（139 条）是否还可能把任务成功率推过 +2pp？如果发射壁垒是主因，Track B 的预期收益需要重估。
