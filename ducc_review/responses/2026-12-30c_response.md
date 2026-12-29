# 2026-12-30c：seed 补丁已按 `balanced` 落地；A′ 四项全过；base 类单条 79 s ⇒ 用 128 episodes

按 `work_order_2026-12-30c.md`（含 `2026-12-30b.md` 背景）执行。**A′ 通过；B′ 已按 128 episodes 提交，结果见文末（跑完补）。**

---

## 1. 补丁落地（`bfcl/envs.py`、`env_manager.py`）

按 §2 的最小侵入写法实现，**`np.repeat` 一行未动**：

| 位置 | 改动 |
|---|---|
| `BFCLWorker.reset`（`envs.py:173`） | 新增 `force_diverse: bool = None`，**只覆盖 hint 判定**；`selected_id` 仍由 `random.Random(seed)` 抽，`self.env.reset(seed=seed)` 不变 |
| `BFCLMultiProcessEnv.__init__` | 新增 `is_diverse`、`diverse_mode="balanced"` 两个属性 |
| `BFCLMultiProcessEnv.reset` | balanced 且训练且启用 hint 时，按 `flags = [j % 2 == 0 for _ in base_seeds for j in range(group_n)]` 传 `force_diverse`；含两条断言（`len(flags)==len(seeds)==num_processes`、`flags[:group_n]==[T,F,...]`） |
| `build_bfcl_envs` / `env_manager.make_envs` | 透传 `diverse_mode` 与 `category_filter`，并打印 `[bfcl] diverse_mode = ... categories = ...` |

**`diverse_mode` 落盘**：探针输出新增 `"diverse_mode": "balanced"` 与 `"categories": [...]`，每次运行都写。

## 2. 子任务 A′：CPU 校验（0 GPU）

`scripts/bfcl_seed_check.py`，`4 prompts × G8`，三次 reset，base 类，balanced：

| # | 校验项 | 结果 |
|---|---|---|
| 1 | **同组同题** | ✅ 三 trial 全部 100% 相同（`multi_turn_base_30 / _51 / _70`） |
| 2 | **组内异质** | ✅ `hint_uniform_within_group = 0.0` |
| 3 | **比例健康** | ✅ 每组严格 `[4,4,4,4]`，整体 `hint_traj_frac = 0.50` |
| 4 | 展平顺序 | ✅ 代码内断言 `flags[:group_n] == [T,F,T,F,T,F,T,F]` 通过 |

**⇒ 你担心的"整组做 8 道不同的题"没有发生**：`seeds` 仍是 `np.repeat`，同组共享同一个 `selected_id`。

### 2.1 我在实现里踩的两个坑（都已修，供你们核对补丁是否被正确落地）

1. **`build_bfcl_envs` 函数体内部自己定义了局部变量 `categories = [...]`**，我的过滤参数叫 `categories` 会被静默覆盖 ⇒ 改名为 `category_filter`。
2. **完整性检查在过滤之前**：`if len(valid_pool_ids) != len(pool_ids): raise` ⇒ 过滤后必然报 "data incomplete" ⇒ 把过滤移到检查之后，并加"过滤后为空即失败"。

两处都会**静默跑成全类别**（第 1 处）或**直接报错**（第 2 处），不会给出错误数据，但值得记一笔。

## 3. 子任务 B′ 的规模：按实测降到 128 episodes

| 类别 | 单条耗时 | 依据 |
|---|---:|---|
| long_context（首次计时） | **108 s** | 32,869 token 的 prompt 占主导 |
| **base（本次，16×G8 前测）** | **79 s** | `tokens_per_s=247`，8 条约 634 s |

**按工作单判据（>35 s ⇒ 128）**：跑 **16 prompts × G8 = 128 episodes**，预计 **≈2.8 GPU·h**（128×79 s）。
base 类 8 条的前测：`parse_fail 0.159`、`env_rejected 0.012`、`hint_traj_frac 0.50`、`hint_uniform_within_group 0.0`、`R_train 0`。

### 3.1 【需你们裁定的口径问题】BFCL 的 `hint_turn_frac` 天然超出 SciWorld 的门控区间

前测 `hint_turn_frac = 0.866`，而门控要求 `∈[0.05, 0.30]`。

**原因**：SciWorld V8 只在 episode 前几步注入；BFCL 的 `action_guidance` 作用于**该轨迹的每一个 user turn**。balanced 下 50% 的轨迹带 hint，且带 hint 的轨迹往往更长 ⇒ 轮级比例被拉到 0.87。

**⇒ 建议 BFCL 上把该项门控改为 `hint_traj_frac ∈ [0.45, 0.55]`（balanced 的期望值 0.50），`hint_turn_frac` 只记录不判。** 否则任何 BFCL 运行都会因这一条被判 FAIL。

## 4. 子任务 B′ 结果（128 episodes，base 类，balanced，4096）

| # | 字段 | 值 | 判据 |
|---|---|---:|---|
| 1 | **`frac_mixed_groups`** | **0.3125**（5/16） | PASS 需 ≥0.35 ⇒ 落在 **BORDERLINE** [0.25,0.35) |
| 2 | `frac_degenerate_groups` | 0.6875 | 记录 |
| 3 | **`R_train_hint` / `R_train_no_hint`** | **0.078 / 0.094**，配对差 **−0.016**（−0.45 SE） | 需 ≥ **+0.10** ⇒ ❌（方向还相反） |
| 4 | `A_hint` / `A_no_hint` | −0.016 / +0.016 | 分层基线若启用，会把受助轨迹整体压低 |
| 5 | `parse_fail_rate` / `env_rejected_rate` | **0.0936 ✅ / 0.1132 ✅** | <0.15 / ∈[0.10,0.40] |
| 6 | `action_before_think_frac` / `reading_differs_rate` | **N/A**（BFCL 无 `<action>` 标签，靠 `clean_model_output` 截断） | — |
| 7 | `hint_traj_frac` / `hint_turn_frac` | **0.500 / 0.500** | traj 0.5 ✅；turn 见 §3.1 |
| 8 | `A_err` / `A_rec` | **−0.166 / −0.129** | 均 <0；投影触发率 **0.25**（4/16 组） |
| 9 | `R_train` | 0.0859（11/128） | — |
| — | `diverse_mode` / `hint_uniform_within_group` | **balanced / 0.0** ✅ | 平衡注入确认生效 |
| — | 成本 | **4645 s = 1.29 GPU·h**，36.3 s/episode，634 tok/s | — |

### 4.1 门控判定：**BORDERLINE**（按工作单 §4 的判据）

- 不满足 PASS：`mixed=0.3125 < 0.35`，且 hint 差 −0.016 `≪ 0.10`，投影触发率 0.25 `< 0.30`。
- 也不满足 FAIL：`mixed ≥ 0.25`，且（hint 差 <0.05 **但** 投影触发率 0.25 ≥ 0.10）。
- **⇒ BORDERLINE：停机汇报，分析"任务子集难度"还是"增强强度太弱"。**

### 4.2 BORDERLINE 的定量分析

1. **`mixed` 的分辨率不够**：5/16 = 0.312，二项 SE = 0.116，95% CI **[0.09, 0.54]**——**与 0.35 不可区分**。要在 0.35 附近做判定需要 64 组（512 episodes，≈5 GPU·h）。
2. **hint 没有帮助，方向还相反**：0.078 vs 0.094，差 −0.016 = **−0.45 SE**（每臂 n=64 时 SE≈0.035）⇒ **在这个样本量下 hint 效应为零**。注意工作单的功率计算按 p≈0.30 估 SE=0.057；实际 p≈0.086 ⇒ SE=0.035，**要检出 0.10 的差需要每臂 ≈180 条**。
3. **组内相关仍强**：若组内独立，p=0.086 时应有的混合组比例是 **0.51**，实测 **0.31**（低约 1.7 倍）——比 SciWorld（0.68 vs 0.19）轻，但同一方向。
4. **`A_err = −0.166 < 0`**：BFCL 的错误轮**不会被拦截重试**（工具报错计入该轮后，trajectory 继续/结束，没有"救回"这一步），所以 err 轮的均值天然低于组均值。**这与 SciWorld 的"拦截—重试—救回"机制不同**，意味着 Bi-RGA 的 `p_rescue > p_clean` 前提在 BFCL 上根本不存在。
5. **`A_rec = −0.129`**，离 −0.15 的判据只差 0.02，但同样是"错误之后继续"造成的，不是信用错配。

### 4.3 【成本】BFCL C1-Probe 远比 SciWorld 贵

| 配置 | 每步 | 60 步 |
|---|---:|---:|
| 16 prompts × G8（128 eps） | **1.29 GPU·h** | **≈77 GPU·h** |
| 8 prompts × G8（64 eps） | 0.65 GPU·h | ≈39 GPU·h |

**原因**：BFCL 单条约 36 s（多轮、每轮最多 20 步），SciWorld 单条约 19 s 且只有 15 轮。
**⇒ 若在 BFCL 上做 C1-Probe，单卡 60 步需要约 77 GPU·h（4 prompts 也只有 19 h）。这必须先由你们决定是否可接受。**

## 5. 产物

- `scripts/bfcl_seed_check.py`（A′，CPU）、`scripts/bfcl_probe.py`（新增 advantage / `A_err` / `A_rec` / `paired_hint_gap` / `projection_trigger_rate`）
- `runs/hijack_rl/bfcl_seed_check.json`、`bfcl_timing_base.json`
- 上游补丁：`bfcl/envs.py`（worker/多进程/build 三处）、`env_manager.py`（透传与打印）


## 6. 请裁决

1. **BORDERLINE 的处置**：(a) 扩到 64 组（512 eps，≈5 GPU·h）把 `mixed` 的分辨率提到 ±0.06；(b) 接受 0.3125 直接进 C1-Probe；(c) 改测 hint 更强的子集（`miss_func` / `miss_param`，那里 hint 是语义提示而非 GT 首动作）。
2. **BFCL 的 C1-Probe 成本 ≈77 GPU·h（16 prompts）/ 39 GPU·h（8 prompts）**，是否可接受；若否，Plan C1（TACA 数学）的评测集更短，应先算成本。
3. **`hint_turn_frac` 在 BFCL 上的门控口径**（§3.1）：建议只判 `hint_traj_frac`。
4. **`A_err<0` 的性质**：BFCL 没有"拦截—重试—救回"，所以 `A_err` 天然为负；这不支持把 BFCL 当作"劫持"场景，只支持当作"反馈质量影响信用分配"的场景。是否要在论文里据此重新定位 BFCL 的角色。
