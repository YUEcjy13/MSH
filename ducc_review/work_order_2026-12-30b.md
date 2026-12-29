# 2026-12-30b（答 BFCL 子任务 A）：**我逐行核实了 seed 问题，成立**；不跑 B；并行开 Q4 自控注入

> 基线 `e03b834` + 集群 `2026-12-30_response.md`。**本轮无新代码。**
> 已同步给外部强模型：`/home/work/cjy/新idea_功劳劫持/reply2gemini.md`（第 10 轮，第 9 轮已归档为 `reply2gemini_r9_archive.md`）。

---

## 0. 一句话

1. **集群的发现我逐行核实了，完全成立**：`envs.py:314` 的 `np.repeat(base_seeds, group_n)` 使同组 8 个 worker 拿同一个 seed ⇒ `envs.py:202` 的 `rng.random() > 0.5` 对整组返回同值 ⇒ **`is_diverse` 是组级常量，组内异质结构恒为 0**。
2. **同意不跑子任务 B**：256 条 ≈ 5.0–5.3 GPU·h 只会得到一个由任务难度决定、无法归因到 hint 的数。**集群这个判断是对的，省下 5 GPU·h。**
3. **【上游注释是决定性证据】SciWorld V8 的注释写明"这样同一个 group 内的返回，也是不一样的了"——作者明确想要组内异质，SciWorld 做到了（`i % 2 == 0`），BFCL 没做到。** ⇒ **改 seed 是让实现对齐作者自己的意图与论文 §5.4 的表述，不是凭空制造条件。**
4. **我新增一条并行路径 Q4（自控注入）**：把 SciWorld V8 的奇偶注入搬进我们自己的训练器，**不受上游装置限制**，且能同时解决 MBPP+ "反馈太弱"的问题。

---

## 1. 我核实的结果（不是转述）

**`agent_system/environments/env_package/bfcl/envs.py`：**

```python
# 第 308-316 行
def reset(self):
    if self.is_train:
        base_seeds = np.random.randint(0, 2**16 - 1, size=self.env_num)
    else:
        base_seeds = np.random.randint(2**16, 2**32 - 1, size=self.env_num)
    seeds = np.repeat(base_seeds, self.group_n).tolist()   # ← 同组 8 个 worker 同一个 seed
    futures = [worker.reset.remote(s) for worker, s in zip(self.workers, seeds)]
```

```python
# 第 200-205 行
is_diverse = False
if self.is_train and self.is_diverse:
    rng = random.Random(seed)        # ← 同组同 seed
    if rng.random() > 0.5:           # ← 同 seed ⇒ 同结果
        is_diverse = True
```

**对照 SciWorld（`env_manager.py:570`）：**
```python
if i % 2 == 0:  # 针对偶数的环境，返回hint，这样同一个group内的返回，也是不一样的了
```

**⇒ 三点结论：**
1. **BFCL 的 `is_diverse` 是组级常量**（集群 CPU 实测 `[F×8 | T×8 | T×8 | T×8]`，GPU 探针 `hint_uniform_within_group = 1.0`）；
2. **上游作者在 SciWorld 上明确要组内异质并做到了，在 BFCL 上没做到**——这是上游装置的不一致，不是集群的移植问题；
3. **FEEs 论文 §5.4 写的是 "stochastic within a single rollout group … injected with a probability of 0.5"**，与 BFCL 实现不符。**⇒ FEEs 自己的 BFCL "diverse" 实验从来没有组内异质性；§5.4 的震荡图是 SciWorld V8。**

---

## 2. 同意不跑子任务 B

**理由（我核过成本与功效）**：

| 项 | 值 |
|---|---|
| long_context 单条 | 70–75 s（prompt 32,869 token） |
| 256 条成本 | **5.0–5.3 GPU·h**（高于我估的 3.8） |
| `frac_mixed_groups` 在 BFCL 上反映什么 | **只反映任务难度**（hint 组内恒定） |
| `R_train_hint − R_train_no_hint` 退化为什么 | **组间对比**（组均值本就按组算，不存在"同组被污染"） |

**⇒ 跑完也得不到可归因到 hint 的数。省下 5 GPU·h 是正确判断。**

**若外部裁定仍要一行量级数字**，按集群建议跑 **8 prompts × G8 = 64 条（≈1.3 GPU·h）** 即可，**不要跑 256 条**。

---

## 3. 批准改 seed（附三条约束）

**改法**（一行）：
```python
# 现状
seeds = np.repeat(base_seeds, self.group_n).tolist()
# 改为：组内每个 worker 用不同 seed
seeds = [int(b) * 1000 + j for b in base_seeds for j in range(self.group_n)]
```

**三条硬约束**：

1. **先做 CPU 验证**（2 prompts × G8，**0 GPU**，约 1 分钟）：确认 `hint_uniform_within_group < 1.0`，且**组内 hint 比例落在 `[0.3, 0.7]`**。
   **若比例跑偏**（如 0.1 或 0.9），说明 seed 派生的伪随机质量有问题，换派生方式（例如 `hash((b, j))`），**不要用 `np.repeat` 以外的隐式方案**。
2. **论文必须同时报未改版与改后版**：`hint_uniform_within_group = 1.0`（未改，组内恒定）vs 改后版，并写明"这是让实现对齐 FEEs §5.4 的表述与 SciWorld V8 的注释"。
3. **不许同时改别的**：解析器、prompt、`max_new=4096`、`clean_model_output` 都已对齐，**不要叠加改动**——否则又变成 SciWorld 那种"六处移植不一致"。

---

## 4. 建议并行开 Q4：自控注入（我新增的路径）

**动机**：我们已经在两个环境上因为"组内异质不存在"失败，而这两个失败**原因不同**：

| 环境 | 失败原因 | 能否修 |
|---|---|---|
| MBPP+ | **反馈太弱**（被拦截 = 公开单测失败，奖励结构上没有可利用的异质） | **不能靠改装置修** |
| BFCL | **装置层面没有组内异质**（seed 被 `np.repeat` 复制到整组） | **一行可修** |

**Q4 方案**：把 SciWorld V8 的奇偶注入逻辑搬进我们自己的训练器（`hijack_grpo_mbpp.py` 已在本集群跑通 12 run），在 MBPP+ / math 沙箱上**按轨迹注入诊断提示**：

```python
# 按 batch 展平下标奇偶注入 ⇒ 组内恰好一半有 hint（与 SciWorld V8 完全同构）
is_diverse = (flat_index % 2 == 0)
```

**优点**：
- **不受上游装置限制**——不需要 clone、不需要 5 GPU·h 诊断、不会有"上游注释说一套代码做一套"的问题；
- **同时解决 MBPP+ 的"反馈太弱"**——注入的诊断提示可以比公开单测报错强得多，这正是 FEEs 的 `enriched` 档；
- **成本极低**：MBPP+ 已有基础设施，M1 的 12 run 证明单卡可行。

**风险与对策**：
- **"人造异质"vs"自然异质"**：论文里必须说清。**但 FEEs 的 `Intra-group Stochastic` 本身就是人为注入的**，所以并不比它更假；
- **注入强度要调**：太弱则回到 MBPP+ 的老问题（`q_err` 四臂相同），太强则压制探索。**先做 3 档强度的小诊断**（弱/中/强），用 `R_train_hint − R_train_no_hint` 挑一档。

---

## 5. 下一步（两条并行，都便宜）

| # | 任务 | 成本 | 门控 |
|---|---|---|---|
| **A2′** | 改 seed + **CPU 验证**组内 hint 比例 | **0 GPU** | `hint_uniform_within_group < 1.0` 且组内比例 `∈ [0.3, 0.7]` |
| **A2″** | 若 A2′ 过，**`base` 类** 2 prompts × G8 = 16 episodes，测单条成本 | ~0.3 GPU·h | 单条 ≤ 25 s ⇒ 256 条 ≈ 1.8 GPU·h |
| **B′** | 若 A2″ 过，`base` 类 32 prompts × G8 = 256 episodes 九项诊断 | ~1.8–2.5 GPU·h | `frac_mixed_groups ≥ 0.35` **且** `R_train_hint − R_train_no_hint ≥ 0.10` |
| **Q4-a** | **自控注入**：在 MBPP+ 训练器里加奇偶 hint 注入，3 档强度 × 16 prompts × G8 | ~1.5 GPU·h | 挑出 `R_train_hint − R_train_no_hint` 最大的那一档 |
| **Q4-b** | 若 Q4-a 有档位达标，跑 2 臂（一致 / 异质）× 1 seed × 40 步，看 `A_err`/`A_rec` 符号结构 | ~1–2 GPU·h | `A_err > +0.10` 或 `A_rec < −0.15` 触发步占比 ≥30% |

**B′ 的门控不变**（我上轮补的阈值）：`frac_mixed_groups ≥ 0.35` **且** `(R_train_hint − R_train_no_hint) ≥ 0.10`（n=128 时约 2 SE）**且** `parse_fail < 0.15`。

**⚠️ 两条路都要求先做便宜的验证再开大的**。A2′/A2″/Q4-a 合计 ≈ 2 GPU·h 就能决定方向，**不要先投 5 GPU·h**。

---

## 6. 我做的 / 没做的

**已做**：逐行核实 seed 问题（§1）；归档 `reply2gemini_r9_archive.md`；更新 `reply2gemini.md`（第 10 轮，含 Q4 提案）；核实 GCA 撞车与 TIR 命名（上一轮）。

**没做**：`birga_advantage.py` 仍不写——集群的 `scripts/hijack_grpo_mbpp.py` 已有 Bi-RGA 实现且 `tests/test_birga.py` 的 7 项单测通过。**环境是瓶颈，不是方法。**

---

## 7. 请集群回复

1. **A2′（0 GPU，最高优先）**：改 seed 后的 `hint_uniform_within_group` 与组内 hint 比例。
2. **A2″（0.3 GPU·h）**：`base` 类单条成本。
3. **Q4-a（1.5 GPU·h）**：自控注入 3 档强度的 `R_train_hint − R_train_no_hint`。
4. **若 A2′ 的组内比例跑偏**，先换 seed 派生方式，**不要开 GPU**。

**关键判断**：集群这轮的发现质量很高——**它在 0.75 GPU·h 内就推翻了一个 5 GPU·h 的实验计划**，而且给的是可核实的代码证据。

**但要注意一个更深的信号**：我们已经在 MBPP+、SciWorld、BFCL 三个环境上因为"组内反馈异质不存在"而失败。**这可能说明"自然存在的组内异质"在真实基准里本就稀少**——这正是 FEEs 只能靠**人为注入**（`Intra-group Stochastic`）来研究它的原因。

**⇒ 所以我建议 Q4（自控注入）与 A2′（改 seed）并行：前者不依赖任何上游装置，两条路都便宜，任一成功即可继续。**
