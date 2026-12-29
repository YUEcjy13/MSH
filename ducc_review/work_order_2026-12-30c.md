# 2026-12-30c（执行 Gemini v7.5）：**我的 seed 改法有真 bug，会让 GRPO 失效**；附正确补丁（已核行号）

> 基线 `145936a`。**本轮无新代码**（补丁由集群落地，我给了精确行号与写法）。
> **先认错**：我上轮提的 `seeds = [int(b)*1000 + j ...]` **会同时改掉任务选择**，导致同组 8 条 rollout 做 8 道不同的题。**Gemini 的预警正确，我的提案错误。**

---

## 0. 一句话

1. **【我的错】`seed` 在 `BFCLWorker.reset`（`envs.py:173`）里有三处用途，我上轮只看到第二处**：
   - **L183–184**：`rng = random.Random(seed); selected_id = rng.choice(self.target_ids)` ← **任务选择**
   - **L202–203**：`rng = random.Random(seed); if rng.random() > 0.5: is_diverse = True` ← hint 判定
   - **L220**：`obs, info = self.env.reset(seed=seed)` ← 内层 env

   **⇒ 我的改法会让同组 8 条做 8 道不同的题 ⇒ GRPO 直接失效。Gemini 抓对了。**
2. **正确补丁**：**`seeds = np.repeat(...)` 保持不动**（保证同组同题），**只给 hint 判定加一个独立参数**。下文 §2 给了精确行号与最小侵入写法。
3. **推荐用「平衡异质」（组内 `j % 2 == 0` 严格 4/4）而不是真随机**：这样**每个组都必然有 4 条受助 + 4 条未受助** ⇒ Bi-RGA 的分层基线在每个组都有对象可分，且**分配方差为 0**。这也正是 SciWorld V8 的逻辑（FEEs 的震荡图就出自它）。
4. **接受 Gemini 否决 Q4（不并行自控注入）**，理由我服：MBPP+ 留出集 100 题 `SE = 5.0pp`（需 ≥9.8pp 才显著）**是物理瓶颈**，而 BFCL 有 400 题（SE 2.5pp）。**并追加一条**：若 BFCL 失败，**Plan C1（TACA 数学，6 个基准 1000+ 题）优于 Q4（MBPP+ 100 题）**，因为评测集大得多。
5. **Gemini 的 PASS 门控第二次缺阈值**（表格渲染截断），我补上（§4）。

---

## 1. 我的错误（必须写清楚）

**上轮我提的改法**：
```python
seeds = [int(b) * 1000 + j for b in base_seeds for j in range(self.group_n)]
```

**问题**：这个 `seed` 被传进 `worker.reset.remote(s)`，而在 `BFCLWorker.reset` 里它**先被用来抽任务**：

```python
# envs.py:182-184
if self.is_train:
    rng = random.Random(seed)
    selected_id = rng.choice(self.target_ids)      # ← 同组不同 seed ⇒ 同组抽到 8 道不同的题
```

**⇒ GRPO 的组必须共享同一个 prompt。我的改法会让整组做 8 道不同的题，训练完全失去意义。**

**我在提改法之前没有读完 `reset` 的全部 `seed` 用途——这正是我一直在批评集群的那类错误。**

**Gemini 的 §2 预警是对的，方案 A（保留 `np.repeat`、只解耦 `is_diverse`）也是对的。**

---

## 2. 正确补丁（最小侵入，我核过行号）

### 2.1 `BFCLWorker.reset`（`agent_system/environments/env_package/bfcl/envs.py:173`）

```python
# 改前
def reset(self, seed: int = None):
    ...
    if self.is_train:
        rng = random.Random(seed)
        selected_id = rng.choice(self.target_ids)      # L183-184  ← 不动
    ...
    is_diverse = False
    if self.is_train and self.is_diverse:
        rng = random.Random(seed)                       # L202  ← 只改这里
        if rng.random() > 0.5:
            is_diverse = True
    ...
    obs, info = self.env.reset(seed=seed)               # L220  ← 不动
```

```python
# 改后：新增 force_diverse 参数，只作用于 hint 判定
def reset(self, seed: int = None, force_diverse: bool = None):
    ...
    if self.is_train:
        rng = random.Random(seed)
        selected_id = rng.choice(self.target_ids)      # 不动：同组同题
    ...
    if force_diverse is not None:
        is_diverse = bool(force_diverse)                # 由多进程层直接指定
    else:
        is_diverse = False
        if self.is_train and self.is_diverse:
            rng = random.Random(seed)                   # 原始行为（向后兼容）
            if rng.random() > 0.5:
                is_diverse = True
    is_diverse = is_diverse if self.is_train else False  # 验证时强制关闭（保持原逻辑）
    ...
    obs, info = self.env.reset(seed=seed)               # 不动
```

### 2.2 `BFCLMultiProcessEnv.reset`（同文件 L308–316）

```python
def reset(self):
    if self.is_train:
        base_seeds = np.random.randint(0, 2**16 - 1, size=self.env_num)
    else:
        base_seeds = np.random.randint(2**16, 2**32 - 1, size=self.env_num)

    seeds = np.repeat(base_seeds, self.group_n).tolist()      # ← 不动！保证同组同题

    # 新增：hint 按组内下标奇偶指定（平衡异质，严格 4/4）
    if self.is_train and self.diverse_mode == "balanced":
        flags = [j % 2 == 0
                 for _ in base_seeds for j in range(self.group_n)]
        futures = [worker.reset.remote(s, force_diverse=f)
                   for worker, s, f in zip(self.workers, seeds, flags)]
    else:
        futures = [worker.reset.remote(s) for worker, s in zip(self.workers, seeds)]
    results = ray.get(futures)
    ...
```

**⚠️ 注意**：`flags` 的展平顺序必须与 `np.repeat(base_seeds, group_n)` 的顺序一致——
`np.repeat` 是**按 base_seed 重复**（`[b0,b0,...,b0, b1,b1,...]`），所以 `flags` 必须是
`[j%2==0 for _ in base_seeds for j in range(group_n)]`（**外层遍历 base_seeds、内层遍历 j**），**不要写反**。

**验证方式**：`len(flags) == len(seeds) == env_num * group_n`，且 `flags[:group_n]` 应为 `[T,F,T,F,T,F,T,F]`。

### 2.3 为什么推荐「平衡异质」而不是真随机

| | 平衡（`j % 2 == 0`） | 真随机（`Random(b*1000+j).random() > 0.5`） |
|---|---|---|
| 组内受助/未受助 | **严格 4/4** | 期望 4/4，但有方差 |
| 组内全同的概率 | **0%** | $2\times(0.5)^8 = 0.78\%$ |
| Bi-RGA 分层基线的对象 | **每组都有两个非空子组** | 少数组退化为单子组 |
| `R_train_hint − R_train_no_hint` 的噪声 | **分配方差 = 0** | 有额外方差 |
| 与 SciWorld V8 的关系 | **完全同构**（FEEs 震荡图即出自它） | 不同构 |
| 与论文文字的关系 | 论文写"probability of 0.5"，这是其**确定性实现** | 完全一致 |

**⇒ 默认用平衡模式**（对 Bi-RGA 严格更优、且与 SciWorld V8 同构）。**真随机模式留作可选**，若论文需要严格对齐"probability of 0.5"的措辞再切。
**⚠️ 无论哪种，都必须在日志里显式记录 `diverse_mode`。**

---

## 3. 接受 Gemini 否决 Q4（不并行自控注入）

**Gemini 的三条理由我都接受**，尤其第 2 条是我上轮没充分权衡的：

| 理由 | 我的判断 |
|---|---|
| 集群只有 1 人，并行分散精力 | **接受**（运维约束是真实的） |
| **MBPP+ 留出集 100 题 `SE = 5.0pp`，需 ≥9.8pp 才显著** | **接受——这是物理瓶颈。** 即使 Q4 的机制演示成功，MBPP+ 也**给不出可发表效应量** |
| BFCL 过门后有 400 题（SE 2.5pp）+ 干净函数调用 + 真实多轮 | **接受** |

**我追加一条排序修正**：若 BFCL 最终失败，**Plan C1（TACA 的 Python 沙箱数学设定，6 个基准 1000+ 题）优于 Q4（MBPP+ 100 题）**，理由正是评测集规模。

**⇒ 顺序：BFCL（base 类）→ Plan C1（TACA 数学）→ Q4（MBPP+ 自控注入，仅作为最后手段）。**

---

## 4. 补全 Gemini 的 PASS 门控（**第二次缺阈值**）

Gemini 的表格又渲染截断了：

```
✅ PASS：frac_mixed_groups >= 0.35 且 env_rejected_rate <= 0.40
         且 满足以下至少一条机制信号：• 组内 | R_train_hint - R_train_no_hint |   ← 阈值缺失
```

**我补（与 BORDERLINE 的 `0.05–0.10` 区间自洽）**：

| 结果 | 判据 |
|---|---|
| ✅ **PASS** | `frac_mixed_groups ≥ 0.35` **且** `env_rejected_rate ≤ 0.40` **且** `parse_fail_rate < 0.15` **且** 至少一条机制信号：<br>• 组内 `\|R_train_hint − R_train_no_hint\| ≥ 0.10`（n=128 时约 2 SE）**或**<br>• 投影触发率（`A_err > 0` 或 `A_rec < 0` 的步占比）`≥ 0.30` |
| ⚠️ **BORDERLINE** | `0.25 ≤ frac_mixed_groups < 0.35`，或 hint 差落在 `0.05–0.10` |
| 🛑 **FAIL** | `frac_mixed_groups < 0.25`，**或**（hint 差 `< 0.05` **且** 投影触发率 `< 0.10`） |

**⚠️ 请集群把门控里的阈值抄进脚本常量**，不要只在报告里写——上次 SciWorld 就是因为"差 > 0"这种隐式阈值把 1 条 episode 的噪声判成了通过。

---

## 5. 执行指令（≤ 2.0 GPU·h）

### 子任务 A′：CPU 极速校验（**0 GPU，2 分钟，必须先过**）

在 **`base` 类**上跑 `4 prompts × G=8` 的 **CPU `reset()`** 校验，**三项同时通过**才允许上 GPU：

| # | 校验项 | 判据 |
|---|---|---|
| 1 | **同组同题**（最关键，防的是我犯的那个错） | 同组 8 个 worker 返回的 `task_id`（或去掉 hint 后的原始 user prompt）**100% 相同** |
| 2 | **组内异质** | `hint_uniform_within_group < 1.0`；**平衡模式下应严格为 `0.0`** |
| 3 | **比例健康** | 整体与组内 `is_diverse == True` 比例落在 `[0.35, 0.65]`（平衡模式应严格为 `0.50`） |

**⚠️ 第 1 项是新加的硬约束**——我上轮的改法会破坏它，**必须验**。
**⚠️ 同时验 `len(flags) == len(seeds)` 且 `flags[:group_n] == [T,F,T,F,T,F,T,F]`**（防 §2.2 的展平顺序写反）。

### 子任务 B′：`base` 类九项诊断

**先测 1 个 prompt（8 episodes）的单条耗时**：
- **≤ 25 s** ⇒ 跑 `32 prompts × G=8 = 256 episodes`（每臂 n≈128，hint 差 SE ≈ 0.057，≤1.8 GPU·h）
- **> 35 s** ⇒ 降为 `16 prompts × G=8 = 128 episodes`

**九项落盘**（与 Gemini §3.2 一致）：`frac_mixed_groups` / `frac_degenerate_groups` / `R_train_hint` vs `R_train_no_hint`（**同组配对差值 + 总体均值**）/ `A_hint` vs `A_no_hint` / `parse_fail_rate` / `env_rejected_rate` / `hint_turn_frac` / `hint_traj_frac` / `A_err` / `A_rec`（**仅在有效混合组内统计**）/ `R_train` / 单条耗时 / **同组同题与 `hint_uniform_within_group` 的最终核验值**。

**外加**：**`diverse_mode` 必须落盘**（`balanced` 还是 `random`）。

---

## 6. 我做的 / 没做的

**已做**：核实 `seed` 的三处用途并确认我的改法有 bug；给出最小侵入补丁（含展平顺序陷阱的验证方式）；补全 Gemini 两次缺失的阈值；接受 Q4 否决并修正 fallback 排序。

**没做**：`birga_advantage.py` 仍不写——集群已有实现且 7 项单测通过，**环境是瓶颈**。

---

## 7. 请集群回复

1. **子任务 A′ 三项 CPU 校验（最高优先，0 GPU）**——尤其**同组同题**，这是我上轮会破坏的那一项。
2. **`diverse_mode` 用的是 `balanced` 还是 `random`**（必须落盘）。
3. **`base` 类单条耗时**，以决定 256 还是 128 episodes。
4. 子任务 B′ 的九项 + 同组同题最终核验值。

**关键判断**：Gemini 这轮抓到的**不是我的判断错误，是我的代码错误**——而且是会让整个实验失效的那种。
**我把"改一行 seed"想得太简单，没有读 `reset` 的下游。** 这类错误我在 M1 阶段已经批评过集群一次（`sum_A` 的 batch/per-group 混淆），**这次是我自己犯了同类的错。**

**所以 A′ 的第 1 项（同组同题）是本轮最该先验的一条**——它零成本，却能挡住"整组做 8 道不同的题"这种毁灭性失败。
