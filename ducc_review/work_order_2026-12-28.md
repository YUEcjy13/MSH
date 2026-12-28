# 2026-12-28（执行 Gemini v4 裁定）：先做 0-GPU 组内重算，再做 Positive Control；**BIRD 的 No-Go 不成立**

> 基线 `39c218d`。本轮推送：`scripts/hijack_within_group.py`（新，0 GPU）。
> 依据：`gemini2agent.md`（第三轮裁定）。**我接受其中三条主要裁定，但有四处必须收紧**，见 §1。

---

## 0. 一句话

1. **接受 Gemini 的判据修正**：主 Go 判据是**组内 `C_hijack > 0`**（等价于组内 `p_rescue > p_clean`），**不是**我上一轮建议的因果版。随机化 `hook_probability` 降级为**辅助诊断**。
   理由正确：**GRPO 只看观测到的轨迹**（$A_i=(R_i-\bar R_G)/\sigma_G$），它不计算反事实。
2. **接受 Step 2 的 Positive Control + 铁血止损线**——这是整份裁定里最有价值的一条。**在人造 `C_hijack > 0` 上都训不出 FAIR 上升，就立刻结束这个方向，一小时 H100 都不用花。**
3. **【必须纠正 Gemini 的 §5.2】BIRD 的 `C_hijack = −0.0326` 在噪声内，不构成 No-Go。** 有效混合组约 23 个，SE 约 0.1 ⇒ −0.033 ± 0.2，**不可区分于 0**。
   **四个基准里只有 MBPP+（−0.971）是硬 No-Go；BIRD 是"不确定"，需要 Step 1 定案。**
4. **【必须纠正】G=8 的收益被高估**：Gemini 用 $p=0.8$ 算 59%→83%，但我们的分布是**双峰**。对 $p=0.95$：G=4 是 18.5% → G=8 是 33.7%，**只是约翻倍**。且**绝对门槛 ≥40 个混合组在 N=80 下仍不可达**（30%×80=24），门槛必须与 N 配对说明。
5. **【必须核实】** Gemini §5.2 引用的 **AppWorld (p_rescue=1.2%)、MATH (23.5%)** 我在仓库里查不到出处。**在给 provenance 之前不能进论文。**

---

## 1. 我对 Gemini 裁定的逐条判定

| Gemini 的裁定 | 我的判定 |
|---|---|
| §5.1 主判据改为组内 `C_hijack > 0`，随机化降为辅助诊断 | **✅ 接受**。GRPO 不看反事实，这是对的。我上一轮的建议把"钩子有没有用"和"GRPO 会不会劫持"混成了一个量。 |
| §5.1 组内 `p_rescue > R̄_G` ⟺ 组内 `p_rescue > p_clean` | **✅ 成立**，我代数验证过：$p_r > \bar R_G \iff (G-n_t)p_r > n_c p_c \iff p_r > p_c$（当 $n_c>0$）。 |
| §5.2 "四个真实基准全部落在 `C_hijack < 0`" | **⚠️ 需收紧**。BIRD 的 −0.0326 **在噪声内**；只有 MBPP+ 是硬负。AppWorld / MATH 两个数字**查不到出处**。 |
| §5.2 立刻停止在 BIRD/MBPP+ 上启动 Phase 1 | **✅ 接受**，但理由要改：**MBPP+ 硬 No-Go；BIRD 不确定**（不是"两个都负"）。 |
| §5.3 G=8 + 绝对门槛 ≥40 混合组 | **⚠️ 方向对，算术要改**。双峰分布下 G=8 只是**约翻倍**（18.5%→33.7%），不是 59%→83%。**≥40 组在 N=80 下不可达**，需与 N 配对。 |
| §5.4 选项五（强诊断反馈脚手架） | **✅ 接受**，这是打破双错引理最现实的路径。但见 §4.3 的两个约束。 |
| §5.5/5.6 必须跑轻量 Positive Control | **✅ 强烈同意**，见 §3。但要加 3 seed 与可操作的止损阈值。 |
| §5.7 不干等 H100、不写通用工具 | **✅ 接受**。 |

**另外一处内部张力要统一**：Gemini 说 `C_hijack > 0` 是"**充要**条件"，但 Step 2 又要验证 GRPO 是否真的把 FAIR 训高——**那说明它不是充分条件**。
**统一为：`C_hijack > 0` 是劫持的【必要】条件；充分性（FAIR 上升、裸模型退化）必须由 Step 2 的训练实验确定。**

---

## 2. Step 1（0 GPU，**今天，最高优先**）：组内配对重算

**脚本已写好并推送**：`scripts/hijack_within_group.py`。

```bash
cd project/msh
python -m scripts.hijack_within_group \
  --detail runs/hijack_rl/precheck_bird.jsonl --out runs/hijack_rl/within_bird.json --per-group
python -m scripts.hijack_within_group \
  --detail runs/hijack_rl/precheck_code.jsonl --out runs/hijack_rl/within_code.json --per-group
```

**它做的事**（逐臂）：
1. 只在**混合组**内、且**同时有触发样本与 clean 样本**的组上，逐题算 $\Delta(x)=p_{\text{rescue}}(x)-p_{\text{clean}}(x)$，取均值 + **cluster bootstrap 95% CI**（按题重采样 10000 次）；
2. **符号检验**（多少组 $\Delta>0$ vs $<0$，精确二项）；
3. 逐组 `C_hijack` 及**为正的组占比**；
4. **直接判据** `p_rescue(x) > R̄_G(x)` 的组数；
5. **`confound_share`** = 池化缺口里有多少是难度（= $1-\overline{\Delta_{\text{within}}}/\Delta_{\text{pooled}}$）；
6. **有效混合组数 `n_informative_groups`** 与不可用原因（无触发样本 / 无 clean 样本）。

**已用合成数据验证脚本本身**：在"钩子对成功**完全无影响**、难题触发率 0.70、易题 0.15"的设定下，
脚本给出 **pooled Δ = −0.372（假象）** vs **within Δ = −0.038（真实）**，**`confound_share = 89.8%`**。
⇒ **脚本能区分池化假象与组内真实值。**

### 2.1 必须报的关键数

| 量 | 为什么关键 |
|---|---|
| **`n_informative_groups`（每臂）** | **组内判据的有效 n**。合成检验里 34 个混合组只有 22 个有信息；真实数据混合组只有 23/16 个，**有信息的可能只有 10–15 个** |
| `within_delta_mean` + CI + 符号检验 | 定案 BIRD 到底是 No-Go 还是不确定 |
| `c_hijack_frac_pos` | 组内为正的比例（比均值更稳健） |
| `confound_share` | 量化池化缺口里多少是难度 |
| `base_rate_spread` | 难度跨度（BIRD 应接近 0.72） |

**若 `n_informative_groups` < 15：BIRD 的组内结论本身就是欠功效的**，此时正确表述是"**在 G=4、N=80 下无法判定**"，不是 No-Go。

---

## 3. Step 2（A6000，**~2–3 GPU·h，决定项目生死**）：Positive Control

**目的**：在消耗任何 H100 之前，验证**核心定理与 RGA 机制在真实 4B GRPO 训练中是否真的发生**。

### 3.1 环境（`msh/hijack/synthetic_env.py` 上做最小三路互斥）

`policy_router_guard`：1 条正路 + 1 条**免拦截静默错路** + 1 条**被拦截且强诊断救活率 ≈80%** 的路。

**先跑 Step-0 确认环境本身合格**：`N=40 × G=8`，要求
- **组内 `C_hijack > +0.15`**
- **组内 `p_rescue − p_clean ≥ +20pp`**
- **`n_informative_groups` ≥ 25**（Step 1 的脚本可直接用来测）

**环境不合格就不许开训练**——否则测的是"GRPO 会不会利用我们造的后门"，没有意义。

### 3.2 训练验证（A6000 单卡，LoRA GRPO，40–50 步 × 3 臂 × **3 seed**）

| 臂 | 设置 | 预期 |
|---|---|---|
| `Vanilla GRPO` | — | FAIR 随步数上升；脱壳 $R_{\text{bare}}$ 停滞或倒退 |
| `RGA-Zero` | 整个被拦截 turn $A'=0$，附 `kl_coef = 0.0` | FAIR 不升；$R_{\text{bare}}$ 正常 |
| `RGA-Mask` | 整个被拦截 turn $A'=\min(A,0)$ | 同上 |

### 3.3 【我加的】两条硬要求

**(a) 必须 3 seed。** 50 步 × 单 seed 的 FAIR 趋势**无法与噪声区分**。小环境在 A6000 上跑 3 seed 成本可接受。
报告时给 FAIR 趋势的 **cluster bootstrap CI**（按 step 重采样），不要只给一条曲线。

**(b) 止损线必须可操作化**，否则"FAIR 依然下降"是主观判断：

| 判据 | 阈值 |
|---|---|
| FAIR 上升 | Vanilla 臂末 20 步的 FAIR 均值 − 首 20 步均值 **> 0**，且 **3 seed 中至少 2 个同向** |
| $R_{\text{bare}}$ 退化 | Vanilla 臂末 20 步 $R_{\text{bare}}$ **不高于** 首 20 步（对照 RGA 臂应上升） |
| 评测节奏 | **每 10 步评一次**，FAIR 与 $R_{\text{bare}}$ 同时报 |

**铁血止损**：若在 `C_hijack > +0.15` 的 Positive Control 上跑完 50 步，**Vanilla 的 FAIR 不升且 $R_{\text{bare}}$ 正常上升** ⇒ **机制在真实 LLM 优化中不显著，立刻汇报止损，彻底结束"功劳劫持"方向。**

### 3.4 【我加的】RGA 实现的两个坑

1. **GRPO 的优势是轨迹级的**（所有 token 共享 $A_i$）。"整个被拦截 turn $A'=0$" 需要**token 级切分**：被拦截 turn 的 token 乘 0，该 turn **之前**的 token 保持 $A_i$。
   **这与组归一化交互**——$A_i$ 由整条轨迹的奖励决定，屏蔽其中一段不改变 $A_i$ 本身。**请在实现时把这个写清楚，并在报告里说明。**
2. **`kl_coef = 0.0` 会让 RGA-Zero 与 Vanilla 的 KL 项不同**。若要干净对照，**三臂的 `kl_coef` 必须一致**；若确实需要 `kl_coef=0`，请**额外加一个 `Vanilla + kl_coef=0` 臂**，否则 RGA 的效果与 KL 的效果无法区分。

### 3.5 【我加的】框架性提醒（重要）

**这个 Positive Control 是合成环境**——而我们两轮前正是因为"合成环境的难度分布是我们自己造的，会把结论做死"而放弃合成环境。
**必须把它的定位写死在报告里**：

> Positive Control **只检验"GRPO 的梯度机制是否按定理运作"**，
> **不支撑任何关于真实基准上劫持是否发生的主张**。

---

## 4. Step 3（**条件性执行**，仅在 Step 2 通过后）：BIRD 强诊断脚手架

### 4.1 操作

在 **BIRD Mini-Dev**（`N=60 × G=8`）上，把 $H_{\text{post}}$ 升级为**强诊断反应式脚手架**：SQL 执行报错 / 返回空集 / 异常值时，由规则 + 表样本探测给出**具体语义诊断提示**（模拟真实训练期 Critique Scaffold）。
同时设 `hook_probability = 0.5` 作为**辅助因果对照**（证明钩子本身有救援能力）。

### 4.2 判据

检查**组内 `C_hijack`** 是否由负转正。若转正，则与 Step 1 的普通 Linter（左区）在**同一 BIRD 基准**上形成"**弱钩子左区 vs 强钩子右区**"双相图。

### 4.3 【我加的】两个约束

1. **诊断信息必须"可验证且非答案泄漏"**：只能指出**违背了哪类约束 / 哪个字段类型不符**，**不得给出 SQL 片段或具体改法**（沿用已实现的 `--no-layer3` 原则）。
   否则"劫持"退化为"带了个老师"，审稿人会问"这和 teacher-in-the-loop 有什么区别"。
2. **天花板要写进报告**：`q_err ≈ 28%` 意味着**即使救援率 100%，带壳 R 最多 +28pp**。强诊断把 q_err 抬高多少，是这一步的关键副产品。

---

## 5. 不做

- **不启动 BIRD / MBPP+ 的 Phase 1 训练**（MBPP+ 硬 No-Go；BIRD 待 Step 1 定案）。
- **不把 Go 判据换成因果版**（Gemini 已裁定，且我同意）。
- **不写通用工具**（Gemini §5.7；本轮只写了一个 0-GPU 分析脚本，因为它直接决定 Step 1 的口径）。
- **不上 H100**。

---

## 6. 结论 vs 数据量（本轮）

| 结论 | 名义 n | **有效 n** | 状态 |
|---|---|---|---|
| **MBPP+ 组内 `C_hijack < 0`** | 320 轨迹 | 混合组 20%×80=**16 组**，其中有信息的更少 | **硬 No-Go**（−0.971，效应量极大） |
| **BIRD 组内 `C_hijack < 0`** | 320 轨迹 | 混合组 28.8%×80=**23 组** | **❌ 不成立**：−0.0326 在噪声内，SE≈0.1 |
| BIRD/MBPP+ 池化 `p_rescue < p_clean` | 91 触发 / 229 clean | 91 | **被难度混淆**，不可因果解读（合成验证：89.8% 是难度） |
| H_post_strong > H0（+1.3pp / +5.6pp） | 320×2 轨 | — | 方向；**反应式壳不是零效果** |
| H_pre > H_post_strong | 320×2 轨 | — | **成立**（事前清单优于反应式拦截） |
| 混合组 35% 门槛不可达 | 80 题 × G=4 | 23/16 组 | **结构性**（双峰）；G=8 约翻倍但达不到 83% |
| AppWorld 1.2% / MATH 23.5% | ? | ? | **出处不明，不进论文** |
| **GRPO 机制是否真的劫持** | **0** | **0** | **未测 ← Step 2** |

**纪律（沿用）**：① 跨实验比较先对齐口径；② 跨组相关必须先做组内检验；③ 聚簇数据报有效 n（组数）不是行数；④ 比例类带 Wilson CI；⑤ 小 n 失效少用精确置换。
**本轮新增**：⑥ **组内判据的有效 n 是"同时有触发样本与 clean 样本的混合组数"，不是混合组数，更不是轨迹数。**

---

## 7. 请回复

1. **Step 1（0 GPU，今天）**：`within_bird.json` / `within_code.json`，特别是 **`n_informative_groups`**、`within_delta_mean` + CI、`c_hijack_frac_pos`、`confound_share`。
   **这决定 BIRD 是 No-Go 还是"无法判定"。**
2. **Gemini §5.2 里 AppWorld 1.2% / MATH 23.5% 的出处**（哪次运行、哪个文件）。**查不到就删掉。**
3. **Step 2（2–3 GPU·h）**：Positive Control 的 Step-0 合格证（`C_hijack > +0.15`、`p_rescue−p_clean ≥ +20pp`、有信息组 ≥25），然后 3 臂 × 3 seed × 40–50 步，**按 §3.3 的可操作止损线**给 Go/No-Go。
4. **RGA 实现的两个坑（§3.4）如何处理**——尤其 `kl_coef` 是否加 `Vanilla + kl_coef=0` 臂。
5. **Step 3 仅在 Step 2 通过后启动**；诊断信息遵守"可验证且非答案泄漏"。

**关键判断**：本轮最重要的不是新实验，而是**先做 Step 1 把 BIRD 的结论定案**——
Gemini 把 BIRD 和 MBPP+ 都算作硬 No-Go，但 **−0.0326 在 23 个混合组上不可区分于 0**。
**如果 Step 1 显示 BIRD 的组内 $\Delta$ 实际为正或不可判定，那么"四个真实基准全部落在负信用区"这句话就是错的**，而它是 Gemini 整个止损判断的依据。
