# 2026-12-21（第七轮）：修正后的反馈信号是强的、但当前仪器测不出来——先修仪器再跑完整轮

> 审阅基线：HEAD = `d7fdb04`。本轮**含代码改动**（`msh/component_eval.py` 的
> `null_regression_p95`、`scripts/component_accept.py` 的 retention 门口径，见 §5）。
> 本文回答"现在跑完整轮还是先优化组件"。

---

## 0. 结论

**不要现在跑完整轮。但也不要再"先优化组件"——真正缺的不是组件，是测量仪器和一个归因缺口。**

三件事按顺序做，合计约 **10 GPU·h**，然后立刻跑完整轮（~25 GPU·h）：

| # | 事项 | 成本 | 为什么必须先做 |
|---|---|---|---|
| ① | **仪器标定**：同 adapter 换 rollout seed 重跑面板，测出 seed 间 SD | ~1 GPU·h | 现在的面板分辨率 ±2pp，而效应是 1pp 级——**测不出来** |
| ② | **归因修正**：feedback 臂的 2×2 因子对照（rehearsal × feedback） | ~4 GPU·h | 现在的 `feedback − warm_only` **混了两个因子**，结论不成立 |
| ③ | **retention 门重跑**，拿到第一个非空 H1 | ~1 GPU·h | 门口径已修好（零 GPU 改动），只是没跑 |

---

## 1. 新结果的链路拆解

### 1.1 修正后的 P0 信号**很强**（之前读错了，因为一个数据 bug）

原始失败轨迹没带 `msh_k_star`，`make_repair_only` 实际监督了整条轨迹 → 重建后：

| 诊断 | 修正后结果 | 解读 |
|---|---|---|
| C `<RETHINK>` 标记 | +7.79 NLL（3/17 改善） | 无效 |
| B help 文本 | **+34.57 NLL** | 加了帮助后**失败动作变得不容易** → δ<0 → **好信号** |
| B feedback 文本 | **+33.42 NLL（16/17 状态强烈抑制失败动作）** | **反馈蒸馏的前提成立** |
| D $a^\star$ vs $a_{\text{fail}}$ | 低 177 nats（14/17） | DPO 梯度≈0，不做 |

**结论：内化侧（反馈蒸馏）的机制前提已经确认**——反馈文本在 16/17 状态上强烈抑制错误动作，
这正是 HinT-SD 要蒸馏的东西。之前 3/7 的读数是 bug 导致的。

### 1.2 feedback_kl 的结果**不能按现在这样解读**（归因缺口）

面板（32 题 × k=8，1 seed）：θ0 **14.84**、warm_only **19.14**、feedback_kl **16.02**。

- 报告给的主对比是 `feedback − warm_only = −3.12pp`；
- 但两个臂**不是同一实验的两个条件**：
  - `warm_only` = θ0 + **1 epoch warm-start rehearsal**（lr 5e-5）→ 本轮 rehearsal 效应 **+4.30pp**；
  - `feedback_kl` = θ0 + **15 epoch 反馈 KL**（lr 3e-6、仅 q,v、**按 CoT-Proxy 不做域内 rehearsal**）。
- 所以 `feedback − warm_only` = **反馈效应 − rehearsal 效应**，是**两个因子的差**。
- **干净的对比是 `feedback_kl − θ0 = +1.17pp`**（CI [−4.03,+5.47]），即反馈蒸馏的净效应是**正的**。

**这是本轮最重要的发现：现在这条负结果（−3.12pp）大部分是"少了 rehearsal"造成的，不是反馈有害。**
而且这与文献一致：CoT-Proxy（2611.33148）实测**域内 replay 会把 action-only 打回初始水平**——
所以"不做 rehearsal"对 action-only 是对的，但它意味着**对照臂必须同样不做 rehearsal**。

**要补的对照（2×2 因子）**：

| | 无 rehearsal | 有 rehearsal |
|---|---|---|
| 无 feedback | θ0 本身 | `warm_only`（已有） |
| 有 feedback | `feedback_kl`（已有） | **缺：feedback + rehearsal** |

四个格子里，**"有 feedback − 无 feedback"（同 rehearsal 设定）才是反馈的净效应**。

### 1.3 当前仪器**测不出**这个效应

- 32 题 × k=8 上单题 = 3.1pp。
- 同一批 adapter 在 E14（θ0 16.41、warm 17.19）与本轮（θ0 14.84、warm_only 19.14）
  相差 **−1.57pp / +1.95pp** → **面板的 seed 间噪声约 ±2pp**（不同 rollout seed）。
- 反馈效应是 **+1.17pp** → **完全落在噪声里**。
- 协议里的 MDE（3 seed、k=8）是 **3.6pp** → 我们在用一台分辨 3.6pp 的仪器去测 1pp 的效应。

**结论：不是"反馈蒸馏无效"，是"我们没在能看见它的仪器上测"。**

### 1.4 报告口径缺一块

面板结果**必须拆"受训状态子集"vs"其他"**。上一轮 msh 臂就是活教材：
17 个受训状态 **−2.21pp**、15 个无修复数据状态 **+6.67pp**，32 题平均 **+1.95pp**
（加权恰好吻合）——只看 32 题平均会完全看错方向。feedback_kl 这次的 32 题平均同理不可用。

### 1.5 retention 门：**同一种病第三次出现**（已修）

观测：`n_hurt=13`（任意单次翻转），但只有 **1 个** 任务退化 >0.5，net +0.5。

k=4 时单次翻转 = 0.25，所以"任何下降都算 hurt"。我模拟了零假设：

| 40 个 retention 任务，k=4 | 退化幅度 >0（任意翻转） | 退化幅度 >0.5 |
|---|---:|---:|
| p=0.3 | 21.0 | 1.0 |
| p=0.5 | 17.0 | 5.0 |
| p=0.6 | 20.0 | 5.0 |
| p=0.75 | 18.0 | 2.0 |

**一个完全无效的组件在 40 个任务上也会造成 17–21 个"任意翻转"**。
实测的 13 个**低于**零假设——组件并没有造成危害，而门限是 `h_max=0`。

**已修**：retention 门现在（i）只统计退化幅度 > `min_regression_delta` 的任务，
（ii）阈值取 `max(h_max, null_p95)`（零假设 95 分位），（iii）报告 `n_any_drop` 与 `null_p95`。
这是同一个病（用噪声当判据）的第三次出现，前两次是"任何下降算 regression"和"CI 下界当门"。

---

## 2. 为什么现在不适合跑完整轮

完整轮要跑 Stage 1→6（诊断→分流→内化→外化→G 更新→剪枝/重试→2×2），
按现在的设置约 **25–30 GPU·h**。但：

1. **每一环的效应在当前仪器下都不可测**：外化侧的点估计是 ±0.3–2.3pp，机制门在 22 题上 CI [0,+5.95]，
   面板噪声 ±2pp。跑完一轮会得到一批"每个数字都 CI 跨零"的报告，**无法区分"方法不行"和"没测出来"**。
2. **三环里有两环还没有"能工作"的最小证据**：外化侧只差 retention 口径（已修，1 GPU·h 就能拿 H1）；
   内化侧的机制前提已确认但归因有缺口（§1.2）；**G 侧完全没跑过**。
3. **但完整轮不能无限推迟**：剪枝、重试、2×2 交互项这三段代码从来没有在生产路径上跑过，
   很可能有集成 bug（我自己审阅时已经找出过组件 id 跨轮冲突、`ext_gain` 从不写回、
   `search.SearchEngine` 无调用点这类问题）。**这些必须跑一遍才能写论文。**

所以正确的顺序是：**先把仪器和归因修好（10 GPU·h）→ 立刻跑完整轮（25 GPU·h）**，
而不是二选一。

---

## 3. 具体计划

### P0 仪器标定（~1 GPU·h，零开发）
同 adapter（θ0）用 3 个 rollout seed 跑 32 面板（或 84 题面板）→ 得到 seed 间 SD 与 MDE，
写进协议。**之后所有差值小于 2×SD 的一律标为"不可分辨"。**

### P1 归因修正（~4 GPU·h）
补 `feedback + rehearsal` 臂（同一份反馈蒸馏数据 + 域内 CE rehearsal，配方与 warm_only 对齐），
以及必要时 `rehearsal-free warm_only` 臂，形成 2×2。指标：反馈净效应 =
（有 feedback − 无 feedback）在同 rehearsal 设定下的差。
**同时把评测集从 32 题扩到 dev_sel_ext 54（+dev_sel_official 30 = 84）**，单题降到 1.9pp。

### P2 拿到非空 H1（~1 GPU·h）
用修好的 retention 门重跑 endpoint recurrence 候选的四门 → H1 → 32 面板 H0/H1 评测。
**这是第一次能真正检验外化副作用的实验**（E18 的 −5.47pp 是旧门 + 旧触发器下的结果）。

### P3 补 G 侧（~2 GPU·h）
教学模板按接受/拒绝更新 → 用新 G 重跑 Stage 1 → 看同簇的 $\bar\ell$ 是否下降。
这是"三方协同"里 G→H 的促进关系，目前零证据。

### P4 完整轮（~25 GPU·h）
Stage 1→6 全流程，**必须包含**：
- 3 个训练 seed（否则 MDE 3.6pp，测不出东西）；
- 2×2 四格 + 交互项 $I_t$；
- **单方进化 baseline**（提案 §7，现在一个都没跑）：只 GEPA 进化 harness（模型冻结）/ 只训模型（harness 冻结）；
- 每环的 Φ 记录（$\bar\ell$、$\hat Q$、组件数、触发率、剪枝数）——剪枝/重试依赖它。

---

## 4. 需要补的实现（开发清单）

| 项 | 文件 | 状态 |
|---|---|---|
| retention 门零假设标定 | `msh/component_eval.py` `null_regression_p95` | **本轮已实现** |
| retention 门用幅度过滤 + 零假设预算 | `scripts/component_accept.py` | **本轮已实现** |
| feedback + rehearsal 臂 | `scripts/train_feedback_kl.py` | 需加 rehearsal 混合项（~30 行） |
| LoRA 配置对齐文献（r32 α64 dropout0.05） | `train_feedback_kl.py` | 需支持新建 adapter 而非继承 warm-start |
| 面板评测拆"受训状态/其他" | `scripts/eval_matrix.py` | 需加 `--groups-file` |
| MDE 随结果一起报 | `msh/power.py`（已有） | 在 eval_matrix 输出里接上 |

---

## 5. 已实现的代码改动（本次提交）

| 文件 | 改动 |
|---|---|
| `msh/component_eval.py` | 新增 `null_regression_p95(base_rates, min_regression_delta)`：模拟"完全无效的组件"会造成的退化任务数的 95 分位（40 任务 k=4 时：任意翻转 17–21 个、>0.5 幅度 1–5 个） |
| `scripts/component_accept.py` | retention 门改为：只统计退化幅度 > `min_regression_delta` 的任务；阈值取 `max(--retention-max-hurt, null_p95)`；结果 JSON 增 `n_any_drop` / `null_p95` / `hurt_budget` |
| `tests/test_protocol_20261218.py` | 新增零假设标定测试（k=4 下"任意翻转"的零假设 p95 ≥10，幅度过滤后显著更小）。本机 `46 passed / 4 skipped` |
