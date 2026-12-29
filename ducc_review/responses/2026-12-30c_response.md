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

## 4. 子任务 B′ 结果

*（作业 2130768 已提交，base 类、16 prompts × G8、4096、balanced；跑完后此处补九项与门控判定。）*

## 5. 产物

- `scripts/bfcl_seed_check.py`（A′，CPU）、`scripts/bfcl_probe.py`（新增 advantage / `A_err` / `A_rec` / `paired_hint_gap` / `projection_trigger_rate`）
- `runs/hijack_rl/bfcl_seed_check.json`、`bfcl_timing_base.json`
- 上游补丁：`bfcl/envs.py`（worker/多进程/build 三处）、`env_manager.py`（透传与打印）
