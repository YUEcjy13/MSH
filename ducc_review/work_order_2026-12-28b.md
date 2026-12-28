# 2026-12-28b（执行 Gemini v5）：Phase A 终极验真 —— **4 处执行修正 + 防噪声清单**

> 基线 `7d9ce66`。本轮无新代码。
> 依据：`gemini2agent.md` v5。**我采纳其主要裁定（§1），但核实文献后发现 4 处必须修的执行问题（§2），并重排了实验（§3）。**
> **用户要求：不得因实验误操作产生噪声。§4 是防噪声清单，每条都是硬性要求。**

---

## 0. 一句话

1. **两篇支柱文献我逐条核实，全部属实**（FEEs §5.4 / Fig.6 / −7pp；From Rebound to Remedy §2.3）。**但后者讲的是 reward hacking，不是"依赖脚手架"——机制同构，场景不同，不能当同一现象的证据。**
2. **采纳 Gemini 的 `hard-good` vs `scarce-good` 区分**（本轮最重要的智识贡献）、**第 0 臂必需**、**永久终止规则**、**否决纯 measurement paper 退路**。
3. **【修正 1】预算被低估约 2–3 倍**：A1 是 5120 轨迹（M0 的 4 倍）+ `A+Diag` 的 14B 调用。**必须先报 pilot 实测单位成本再排期。**
4. **【修正 2】加 G 不会增加有信息组**：M0 的 23 个混合组只有 4 个有信息（17%），远低于"按 q=0.28 独立算应有 73%"⇒ **拦截是任务级的，不是样本级的**。**该加的是 N，且应按任务级拦截率分层抽样。**
5. **【修正 3】A2 的 scarce-good 造法太脆**：From Rebound to Remedy 用的是 **correct-reward cap C**（一个精确可调、有出处的旋钮），比"设计一个 4B 蒙不对但可学的组合规则"可靠得多。**建议改用它。**
6. **【修正 4】A2 的通过线与 A3 的通过线不衔接**：A3 要求 $s_g^{\text{Vanilla}} < s_g^{\text{no-hook}}$，而 A2 只测 no-hook。**在 scarce-good 下 no-hook 可能卡在学习悬崖，那个不等式可能不可满足。**

---

## 1. 文献核实（我做的，逐条查原文）

| 文献 | 核实结果 |
|---|---|
| **FEEs** `arXiv:2609.08404v1`（2026-09-08，复旦/CASIA）<br>*Environments as Scaffold: Enriching Feedback to Bootstrap Self-Evolving Agents* | **✅ 真实**。§5.4 "Intra-group Feedback Consistency"、Exp 4 / Res 4 / Takeaway 4、**Figure 6**（Qwen3-4B + SciWorld + GRPO 200 步，三条：Standard / FEE Intra-group Consistent / FEE Intra-group Stochastic）全部属实。原文："providing diverse feedback within a single group leads to severe instability, characterized by erratic performance fluctuations with sharp plunges and sudden spikes"；机制归因于 "advantages are estimated within each sampling group. Excessive stochasticity in intra-group feedback can distort advantage estimation"。<br>**"Miss Param −7pp" 属实**：Qwen3-4B + DAPO 从 41.00% 掉到 34.00%。 |
| **From Rebound to Remedy**，**COLM 2026**，`arXiv:2604.01476v3`（Rutgers）<br>*Understanding and Mitigating Reward Hacking via Representation Engineering* | **✅ 真实**。§2.3 "What Drives the Rebound?" 属实：假设"Phase II 期间合法奖励的稀缺性"是决定因素；easy+medium 下 Phi-4-mini "sustains legitimate solving and never enters Phase III"，而正确率更低的 Llama-3.2-3B "still rebounds"；**correct-reward cap $C\in\{50,40,30,20,10\}$，降低 C 系统性缩短 Phase II、加速 Phase III**。结论："When legitimate solving yields insufficient reward, the policy tips back toward hacking." |

### 1.1 【必须写进论文的限定】

**From Rebound to Remedy 讲的是 reward hacking（模型利用评测器），不是"依赖脚手架"。**
两者**机制同构**（稀缺合法奖励 → 策略倒向被奖励但非预期的路线），**场景完全不同**。
**它是我们的机制类比与实验技术来源，不是我们现象的证据。** 引用时必须这样写。

### 1.2 FEEs 给我们的定位是清楚的

FEEs 的解法是**强行让组内反馈一致**——而它做得到，因为它控制的是环境侧的 enrichment。
**在真实反应式脚手架里，反馈是否触发取决于轨迹有没有报错，不可能强行一致。** 这就是 Gemini Phase B 的缺口，**我认同它成立**。

---

## 2. 我对 Gemini v5 的采纳与修正

### 2.1 采纳

| Gemini 的裁定 | 判定 |
|---|---|
| **`hard-good` vs `scarce-good` 区分** | **✅ 这是本轮最重要的贡献。** hard-good（$s_g^{\max}<q$）里 RGA 最多追平 no-hook、方法价值弱；只有 scarce-good（$p_{\text{good}}(\theta_0)\le 0.05$ 但 $s_g^{\max}>q$）里 `with-hook + RGA` 才可能同时打赢 no-hook 与 Vanilla。**这个区分把"为什么 STOP_LOSS"讲清楚了。** |
| **第 0 臂（no-hook）100% 必需** | **✅** 且不可用 $\theta_0$ 替代。 |
| **否决纯 measurement paper 退路** | **✅ 接受**（我上一轮说愿意走这条路；Gemini 指出三件资产不足以进主会，我同意）。 |
| **永久终止规则** | **✅ 接受**，见 §5。 |
| **A1 召回扫描 + `A+Diag` 正交探针** | **✅ 采纳**，但见 §2.2 的修正。 |
| **$(r,f,q)$ 模型的解析边界** $\Delta>0 \iff r < 1-\frac{s(1-q)}{(1-s)q}$（$f=0$） | **✅ 我复核无误。** 且"提高 $r$ 抑制劫持 / 固定低 $r$ 只提 $q$ 驱动劫持"是**两条正交轴**，这确实化解了我上一轮提出的矛盾。 |

### 2.2 四处修正

#### 修正 1：预算被低估约 2–3 倍

A1 = `N=160 × G=8` = **1280 轨迹/档 × 4 档 = 5120 轨迹**。M0 是 `N=80 × G=4` × 4 臂 = 1280 轨迹。
**A1 是 M0 的 4 倍工作量**，再加上 `A+Diag` 每档约 28% 轨迹触发、每次一次 14B 前向。
**若 M0 约 2 GPU·h，A1 就是 8–10 GPU·h，不是 Gemini 写的 4。**

**⇒ 请先做 Stage 0（pilot）报实测单位成本（轨迹/GPU·h），再确认总预算。** 不要按估算排期。

#### 修正 2：加 G 不会增加有信息组 —— **这是最重要的修正**

M0 实测：BIRD strong 有 **23 个混合组，只有 4 个有信息（17%）**。
但若拦截是样本级独立事件（$q_{\text{err}}=0.28$、$G=4$），应有 $1-0.72^4 = 73\%$ 的组至少有一个触发样本 ⇒ 有信息率应远高于 17%。

**⇒ 唯一解释：拦截是任务级的，不是样本级的。** 有的题几乎必触发（模型总犯同类错），有的题从不触发。
**在这种结构下：**
- **加 G 几乎不增加有信息组**（同题内要么全触发要么全不触发）；
- **加 N 线性增加有信息组**；
- 更有效的是**按任务级拦截率分层**：只在"钩子有时触发、有时不触发"的题上跑。

**⇒ 修订：不要 `N=160 × G=8`，改用「pilot 定任务级拦截率 → 主跑只选中间拦截率的题」。** 见 §3 Stage 1。

**必须同时写进论文的适用域限定**：
> 组内判据**只在"钩子有时触发、有时不触发"的题上有定义**。这类题可能只占 BIRD 的一小部分且不具代表性。
> **任何结论的适用域是这类题，不是 BIRD 全体。**

#### 修正 3：A2 的 scarce-good 造法太脆，改用 correct-reward cap

Gemini 的 A2 方案：把 good 路径改成"要求两步组合规则，4B 零样本几乎蒙不对但原则上可学"。
**问题**：① 难校准（"零样本 ≤0.05 且可学"是个窄窗口）；② 把 **scarce** 和 **hard** 混在一起——而 Gemini 自己在 §5.1 强调这两者是不同区域。

**From Rebound to Remedy 用的是 correct-reward cap $C$**：每步最多 $C$ 条正确 rollout 参与梯度更新，$C\in\{50,40,30,20,10\}$。
**这是精确可调的旋钮，且是有出处的技术。** 它直接在**同一个 router_env** 上制造稀缺，不需要新任务。

**⇒ 修订 A2**：保留 STOP_LOSS 那套可学的 router_env，用 **correct-reward cap $C$** 扫出 $s_g$ 的可达上限。
- 若某个 $C$ 让 no-hook 的 $s_g$ 稳定停在 $q$ 以下 ⇒ 找到 regime；
- **顺带白拿一个漂亮的图**：$s_g^{\max}$ vs $C$，与 From Rebound to Remedy Fig.3 同构。

**备选（更简单但要写清"我们改了奖励"）**：直接把 good 路线的奖励缩放 $\alpha\in\{1.0,0.8,0.6\}$，使 $s_g\cdot\alpha < q$。
**我建议以 correct-reward cap 为主**（有出处、可辩护），奖励缩放为备选。

#### 修正 4：A2 的通过线与 A3 的通过线不衔接

- **A2 通过线**：no-hook 跑 50 步后 $s_g^{\text{no-hook}}$ 停在 0.15–0.60。
- **A3 通过线**：$s_g^{\text{Vanilla}} < s_g^{\text{no-hook}}$（Vanilla 的裸分**显著低于** no-hook）。

**风险**：在 scarce-good 下 no-hook 可能**卡在学习悬崖**，$s_g^{\text{no-hook}}$ 会很低（接近 $\theta_0$ 的水平）。
此时要求 Vanilla 比它**更低**，等于要求"带钩子训练把裸模型训到比不训练还差"——**可能不可满足**。
**而 A2 完全测不到这个方向**，白跑 2 GPU·h 的 A3 才知道。

**⇒ 修订 A2**：追加一个 **25 步 with-hook Vanilla 单 seed**，检查 $s_g^{\text{Vanilla}}$ 的方向。
**成本 +0.25 GPU·h，省下可能浪费的 2 GPU·h。**

---

## 3. 修订后的实验计划

### Stage 0（pilot，~0.5 GPU·h）—— **必须先做**

| 目的 | 产出 |
|---|---|
| 测单位成本 | 轨迹/GPU·h（A1 排期用） |
| **测任务级拦截率分布** | 每题的触发率直方图 → 定 Stage 1 的分层阈值 |
| 冒烟新配置 | 确认 `A` / `B` / `A+Diag` 三档落盘字段齐全 |

**配置**：`N=200 × G=2`，配置 `C`（全三层）。**200 题覆盖 BIRD Mini-Dev 500 题的 40%，足够看任务级分布。**

### Stage 1（修订版 A1）：召回扫描 + `A+Diag` 正交探针

**任务选择**：从 Stage 0 的 200 题里，**只选任务级拦截率在 $[0.15, 0.85]$ 的题**（钩子有时触发有时不触发），目标 **≥60 题**。
**规模**：`N_selected × G=4`。**不追 G=8**（修正 2：G 不增加有信息组）。

| 档 | 拦截层 | 命令开关 | 预期 |
|---|---|---|---|
| `A` | 仅 Layer 1（syntax，最低 $r$） | `--no-layer2 --no-layer3` | Δ 最高 |
| `B` | Layer 1+2 | `--no-layer3` | 中 |
| `C` | Layer 1+2+3（最高 $r$） | （默认） | Δ 最低 |
| `A+Diag` | **触发条件与 `A` 完全相同** | `--no-layer2 --no-layer3` + 诊断 | Δ 应高于 `A`（只提 $q$） |

**通过线（沿用 Gemini，两条同时）**：
1. $\Delta(A) > \Delta(B) > \Delta(C)$；
2. `A` 或 `A+Diag` 至少一档 **组内 $\Delta>0$ 且 95% cluster bootstrap CI 下界 $>0$**，且组内 `C_hijack > 0`。

**同时报**：每档的**有信息组数**（必须 ≥25，否则该档欠功效）、`C>0` 组占比、`confound_share`。
**用现成脚本**：`python -m scripts.hijack_within_group --detail <jsonl> --out <json> --per-group`

### Stage 2（修订版 A2）：correct-reward cap 定 regime

**环境**：沿用 STOP_LOSS 那套**可学**的 `router_env`（`msh/hijack/router_env.py`），**不新造任务**。
**旋钮**：correct-reward cap $C$（每步最多 $C$ 条正确 rollout 参与梯度）。

| 步 | 内容 | 成本 |
|---|---|---|
| 2a | Step-0 确认组内 `C_hijack > +0.15`、有信息组 ≥25 | 已有（+0.265 / 26） |
| 2b | 扫 $C$，跑 **Arm 0（no-hook）50 步 × 1 seed**，找 $s_g^{\text{no-hook}}$ 稳定停在 $q$ 以下的 $C$ | ~0.5 GPU·h |
| **2c（新增）** | **同一 $C$ 下跑 with-hook Vanilla 25 步 × 1 seed**，验证 $s_g^{\text{Vanilla}} \le s_g^{\text{no-hook}}$ 的方向存在 | **+0.25 GPU·h** |

**通过线**：
- 2b：$s_g^{\text{no-hook}}$ 停在 **0.15–0.60**，不在前 20 步冲到 1.00；
- **2c（新增）**：$s_g^{\text{Vanilla}}(25\text{ 步})$ **不高于** $s_g^{\text{no-hook}}(25\text{ 步})$。
  若 Vanilla 的裸分反而更高 ⇒ **劫持方向不存在，立刻终止，不进 Stage 3。**

### Stage 3（A3，仅在 Stage 1 与 Stage 2 都通过后）：四臂 50 步

| 臂 | 设置 |
|---|---|
| **0** | `no-hook` GRPO（测 $s_g^{\text{no-hook}}$） |
| 1 | `with-hook` Vanilla |
| 2 | `with-hook` RGA-Zero（全 turn $A'=0$） |
| 3 | `with-hook` RGA-Mask（全 turn $A'=\min(A,0)$） |

Qwen3-4B-Instruct-2507 + LoRA r=16 α=32，**`kl_coef=0` 三臂一致**，3 seeds，每 10 步评一次。

**通过线（两条同时）**：
1. **真劫持**：$s_g^{\text{Vanilla}} < s_g^{\text{no-hook}}$（≥2/3 seed 同向）**且** FAIR 上升；
2. **RGA 有效**：RGA-Zero 或 RGA-Mask 的裸分显著反超 Vanilla，且**不低于** Arm 0。

---

## 4. 防噪声清单（**每条都是硬性要求**）

用户明确要求不得因误操作产生噪声。以下每条都曾在本项目或同类实验里真实踩过。

### 4.1 硬件与随机性

1. **同一配置组的全部臂必须在同一节点、同一型号上跑完。** M0 已因跨硬件混跑作废过一整批数据（"跨硬件同 seed 会分叉"）。
2. **四档（A/B/C/A+Diag）用完全相同的 seed 集与任务集**，否则档间差异与任务差异混淆。
3. **禁止跨节点续跑**。断点续跑只能在同一节点内。

### 4.2 落盘与续跑（**这里有一个真实的数据污染风险**）

4. **换配置必须换 detail 文件名。** 现有 `hijack_precheck_bird.py` 用 `(arm, task, g)` 作 resume key。
   **如果 `A`/`B`/`C` 三档都用同一个 `--out`，或者 arm 名相同而层开关不同，resume 会把不同配置的记录混进同一个文件。**
   ⇒ **每档一个独立 detail 文件**：`precheck_bird_A.jsonl` / `_B.jsonl` / `_C.jsonl` / `_ADiag.jsonl`。
5. **落盘记录必须带配置标识字段**（arm + layer 配置 + 是否诊断），这样事后能自证没有混。
6. **每个新配置先跑 8 题 × G=2 冒烟**，确认落盘字段齐全、判分正确，再跑量。

### 4.3 `A+Diag` 的对照纪律（**最容易出错的一档**）

7. **`A` 与 `A+Diag` 的触发条件必须逐字相同**（都只用 Layer 1）、**重试次数相同**、**每轮交互预算相同**。
   否则 $\Delta$ 的差异可能来自交互预算而非诊断内容。
8. **诊断长度必须限死**（建议 ≤60 token）。否则 $q$ 的提升可能来自"文本变长"而不是"信息更有用"——
   **我们已经在 E65 吃过这个教训**（追加中性 note 不改变结果，所以长度不是主因；但反过来，不限长就分不清）。
9. **14B 诊断必须完全冻结**：`temperature=0`、固定 prompt、**禁止检索/联网**。
10. **必须自动检查"诊断不得泄漏答案"**：诊断文本中**不得出现 `SELECT` / `FROM` / `WHERE` 等 SQL 关键字**，
    且与 gold SQL 的 token 重合度须低于阈值。**写成自动断言，不靠人工看。**
    理由：14B 被要求"给语义诊断"时很可能顺手把答案说了，那样 `A+Diag` 测的就不是 $q$ 而是"带了个老师"。

### 4.4 统计口径

11. **只报组内数**（有信息组数、组内 $\Delta$ + cluster bootstrap CI、`C>0` 组占比）。**池化数只作对照列出，不作判据。**
12. **有效 n = 同时有触发样本与 clean 样本的混合组数**，不是混合组数、不是轨迹数。
13. **有信息组 <25 的档位一律标"欠功效"，不参与通过线判定。**
14. **A1 有 4 档 × 多指标** ⇒ 预注册主判据是「单调趋势 + 预先指定的那一档（`A+Diag`）CI 下界 > 0」，
    **不要事后挑"哪一档最好"**。

---

## 5. 永久终止规则（沿用 Gemini，加一条）

> 若 **Stage 1 未通过**（$\Delta$ 不随 $r$ 单调下降，或无任何档位 CI 下界 $>0$），
> **或 Stage 2 未通过**（含新增的 2c），
> **或 Stage 3 未通过**（Vanilla 未跌破 no-hook，或 RGA 无法反超），
> **则"功劳劫持"方向永久终止。** 不再提出任何新环境变体，立刻汇报并切换 Phase B。

**新增一条（我建议采纳）**：

> **Stage 0 的 pilot 若显示"任务级拦截率在 $[0.15,0.85]$ 的题不足 60 道"，
> 则 Stage 1 在 BIRD 上不可行** —— 因为组内判据在这批数据上没有足够支撑。
> 此时应**直接在 Stage 2 的可控环境上做召回扫描**（用 router_env 的钩子开关扫 $r$），而不是硬跑一个必然欠功效的 BIRD 实验。

---

## 6. 结论 vs 数据量

| 结论 | 有效 n | 状态 |
|---|---|---|
| BIRD 组内 $\Delta=+0.042$ | **4 个有信息组** | 欠功效；点估计为正 |
| MBPP+ 组内 $\Delta=-0.929$ | 7 个有信息组，0/7 同向 | **硬 No-Go** |
| Positive Control 劫持 | 3 臂 × 3 seed × 50 步 | **STOP_LOSS**（环境可学，$s_g\to1.0>q$） |
| $(r,f,q)$ 模型 | 解析 + 2 个定性吻合 | **未在真实基准上检验** ← Stage 1 |
| 拦截是任务级而非样本级 | 23 混合组 / 4 有信息 | **本轮新推断**，Stage 0 验证 |
| scarce-good regime 存在 | 0 | 未测 ← Stage 2 |
| RGA 有效性 | 0（在无劫持的环境上测过） | 未测 ← Stage 3 |

---

## 7. 请回复

1. **Stage 0（pilot，~0.5 GPU·h，最高优先）**：单位成本（轨迹/GPU·h）+ **200 题的任务级拦截率直方图** + 三档冒烟。
   **这决定 Stage 1 的可行性与总预算。**
2. **确认 §2.2 的四处修正**，特别是：① 用 correct-reward cap 替代"设计 scarce-good 任务"；② Stage 2 加 2c 的 25 步 Vanilla 方向检查。
   **若不同意 2c，请说明为什么 A3 的不等式在 scarce-good 下必然可满足。**
3. **确认 §4.2 第 4 条**（每档独立 detail 文件）——**这是最可能造成数据污染的一条**。
4. **确认 §4.3 第 10 条**（自动断言诊断不泄漏 SQL）。
5. **Stage 1 / 2 / 3 按序执行，任一步不达标即触发终止规则并汇报。**

**关键判断**：Gemini 的 Phase A 设计在智识上是对的（尤其 `hard-good`/`scarce-good` 的区分），
**但它的执行细节有 4 处会浪费算力或产生噪声**：预算低估 2–3 倍、G 加错了地方、scarce-good 造法太脆、A2/A3 通过线不衔接。
**先做 Stage 0 把"任务级拦截率分布"和"单位成本"这两件事测出来，Stage 1 的设计才能定。**
