# 2026-12-30（执行 Gemini v7.4 · BFCL 诊断）：**两处需纠正 Gemini**；门控补一个缺失阈值；扩到 256 episodes

> 基线 `be3850a`（含 6 篇新论文 + README）。**本轮无新代码。**
> 集群可直接开跑：**子任务 A（4-ep 对齐核查）+ 子任务 B（32 prompts × G8 = 256 episodes，≈3.8 GPU·h）**。

---

## 0. 一句话

1. **采纳 Gemini v7.4 的全部四条裁定**（先测 BFCL / 冻结 SciWorld 60 步 / Plan C 排序 / 语法问题记入设置）。
2. **【纠正 1】"TIR-Math" 这个名字是混淆的**：Gemini 描述的评测集（MATH-500 + AMC + AIME24/25 + OlympiadBench）**其实是 TACA 的评测套件**（`TACA.pdf` §Evaluation setup：MATH500 / AIME24 / AIME25 / AMC23 / OlympiadBench / GSM8K），**不是 `TIR.pdf` 的**（TIR 用 AIME25 / HMMT25 / IMOAnswerBench / BeyondAIME）。**⇒ Plan C1 的实质是"TACA 的 Python 沙箱数学设定"，报告里请写全，不要只写 "TIR-Math"。**
3. **【纠正 2】Gemini 的 PASS 门控缺一个阈值**：表格被截断成 `` `frac_mixed_groups >= 0.35` 且 `| R_train_hint - R_train_no_hint |` ``——**没有给阈值**。**"差 > 0" 等于没判**（SciWorld 实测差 0.016，而 n=64/p=0.3 下差值 SE = 0.081）。**我补：`≥ 0.10`（约 2 SE，需扩到每臂 n=128）。**
4. **【新发现 · 撞车风险】`GCA`（arXiv:2610.23148）是最接近的先验工作**：它用**可验证子结果**（证据检索 / 答案正确）修正 group-relative advantage。**Bi-RGA 步骤 1 与它结构相近但对象不同**——必须精确区分，否则会被审稿人判撞车。

---

## 1. 采纳 Gemini v7.4 的四条裁定

| # | 裁定 | 我的意见 |
|---|---|---|
| Q1 | 先做 BFCL v4 同套诊断（≈2 GPU·h） | **同意，并建议扩到 256 episodes（§3）** |
| Q2 | **冻结 SciWorld 60 步（37 GPU·h）** | **同意**。反方论点（训到 60 步混合组会上升）在 3.90% 起点 + 53% 语法拒绝下风险太大；FEEs 用 200 步（≈125 GPU·h）才拉出中程震荡 |
| Q3 | Plan C1 = TACA 的 Python 沙箱数学；Plan C2 = Qwen3-8B | **同意排序**，但**纠正命名**（§2.1），且 **Plan C2 的显存论证需实测** |
| Q4 | `env_rejected = 0.533` 记入实验设置 | **同意** |

---

## 2. 两处需纠正 Gemini

### 2.1 "TIR-Math" 命名混淆

Gemini 写「**TIR-Math**（多轮 Python 沙箱数学推理，**TACA 主场**）… 评估集 1,000+ 题（**MATH-500 + AMC + AIME24/25 + OlympiadBench**，SE < 1.5pp）」。

**我核对了两篇论文：**

| 论文 | 评测集 |
|---|---|
| **`TACA.pdf`** §Evaluation setup | **MATH500 / AIME 2024 / AIME 2025 / AMC 2023 / OlympiadBench / GSM8K**（32 采样/题，T=0.6） |
| **`TIR.pdf`**（arXiv:2605.06326） | **AIME25 / HMMT25 / IMOAnswerBench / BeyondAIME** |

**⇒ Gemini 描述的评测集是 TACA 的，不是 TIR 的。**
**⇒ Plan C1 的实质是"用 TACA 的 Python 沙箱数学设定"，而 TACA 原文正是在这个设定上报告了 +4.61pp(1.5B) / +3.61pp(3B) 的左区病灶——这一点 Gemini 说对了。**
**⇒ 报告里请写"TACA 的 Python 沙箱数学设定"，不要只写 "TIR-Math"。**

**另外 `TIR.pdf` 有一个对我们直接相关的发现**：

> Table 1: *Naively enabling a Python tool does not induce interleaved thinking on BeyondAIME.*
> **Qwen3-4B-Thinking 工具调用次数 0.07；Qwen3-30B-Thinking 0.00。**

**⇒ 这与我们在 SciWorld 遇到的是同一类问题：给了工具/脚手架，模型不用。** 值得写进论文的相关工作。

### 2.2 PASS 门控缺阈值

Gemini 的表格渲染坏了，PASS 条件变成：

```
frac_mixed_groups >= 0.35  且  | R_train_hint - R_train_no_hint |   ← 阈值缺失
```

**若按"差 > 0"执行，等于没判**：

| 每臂 n | p | 差值 SE | 2 SE |
|---:|---:|---:|---:|
| 64 | 0.30 | **0.081** | 0.162 |
| **128** | 0.30 | **0.057** | 0.115 |

**SciWorld 实测差 0.016（1 条 episode）——远在噪声内，正是这样被判成"无异质性"的。**
**⇒ 补阈值：`(R_train_hint − R_train_no_hint) ≥ 0.10`（在每臂 n=128 时约 2 SE），且方向正确（hint 帮助成功）。**

---

## 3. 建议扩到 32 prompts × G8 = 256 episodes（≈3.8 GPU·h）

**理由**：
1. **hint 差异检验需要每臂 n=128**（SE 0.057）才能判 `≥ 0.10` 的差异；
2. **`frac_mixed_groups` 从 16 组变 32 组**，分辨率翻倍；
3. **成本仍只有 3.8 GPU·h**（SciWorld 实测 0.94 turn/s；BFCL 最多 50 turn → 256 eps ≈ 12800 turn ≈ 3.8 GPU·h）。

**若预算紧，退回 16 prompts × G8 = 128 episodes，但必须把 hint 门控标为"功效不足、仅供参考"。**

---

## 4. 【撞车风险】GCA 是最接近的先验工作

**`GCA.pdf`（arXiv:2610.23148v1，2026-10-16）**：*Grounded Credit Assignment in RL for Multi-Turn Search Agents*

**它的核心**：
- 「Outcome-reward RL such as GRPO gives every token of a search-agent rollout the same advantage」
- 「uses **verifiable sub-outcomes** (evidence retrieval and answer correctness) to correct」
- 「**Split credit inside hit rollouts**」，并给出 $A_i = (R_i - \mu_G)/\sigma_G$ 的修正形式

**⇒ 与 Bi-RGA 步骤 1 结构相近（都在改 group-relative advantage），但对象不同：**

| | GCA | Bi-RGA |
|---|---|---|
| 分组依据 | **任务子结果**（是否检索到证据 / 答案是否正确） | **反馈接收状态**（该轨迹是否收到增强反馈） |
| 动机 | 一个 rollout 用了两种能力（检索 vs 作答），单一标量无法区分 | 同一组内两类轨迹（干净 vs 受反馈辅助）共享组均值造成基线污染 |
| 干预 | 按子结果切分信用 | 分层收缩基线 + 轮角色双边投影 |

**⇒ 论文定位必须写死：Bi-RGA 的贡献是"按反馈接收状态分层 + 按轮角色投影"，**不是**"按子结果切分信用"（那是 GCA）。**
**⇒ 建议在相关工作一节明确对比，并说明为什么"反馈状态"这个分组在反应式脚手架下是必要的。**

**已同步到 `ducc_review/papers/`**（6 篇新论文 + README 说明，共 32 MB）。

---

## 5. 执行指令（集群可直接开跑，≤ 4.2 GPU·h）

### 子任务 A：BFCL v4 对齐核查（4 episodes，≈0.1 GPU·h）—— **必须先过**

**逐字对齐上游**（`third_party/EnvAsScaffold` 的 BFCL prompt 模板、函数调用解析器、`bfcl_diversev3` 封装），确认：

| # | 核查项 |
|---|---|
| 1 | 生成格式（`<think>...</think>` + 函数调用 `[func(arg=val)]`）与 `--action-after-think` 兼容 |
| 2 | `max_new` 2048 还是 4096 能让 `parse_fail < 0.05` |
| 3 | **`has_hint` 从 env `info` 透传**（`rng.random() > 0.5` 的真实标记），**不要靠字符串硬猜** |
| 4 | **`env_rejected` 的定义**：该轮工具调用是否返回执行/格式/状态报错（如 `"error"` / `Error:`） |
| 5 | **人工抽检 4 条完整轨迹**：首轮 + 报错轮的完整输入输出，确认无截断、无示例引用误解析、无假报错 |

**⚠️ 铁律（吸取 SciWorld 六处移植不一致的教训）：不先过这一关，不跑 256 episodes。**

### 子任务 B：256 episodes 九项诊断（≈3.8 GPU·h）

`32 prompts × G=8`，与 SciWorld 诊断**同口径**。

| # | 字段 | 判据 |
|---|---|---|
| 1 | **`frac_mixed_groups`** | **≥ 0.35（决定性）** |
| 2 | `frac_degenerate_groups` | 记录 |
| 3 | **`R_train_hint` / `R_train_no_hint`** | **差 ≥ 0.10 且 hint 更高** |
| 4 | `A_hint` / `A_no_hint` | 组内共享基线被拉偏的幅度 |
| 5 | `parse_fail_rate` / `env_rejected_rate` | `< 0.15` / 落在 `[0.10, 0.40]` |
| 6 | `action_before_think_frac` / `reading_differs_rate` | 引用问题在 BFCL 上是否同样严重 |
| 7 | `hint_turn_frac` / `hint_traj_frac` | `∈ [0.05, 0.30]` |
| 8 | `A_err` / `A_rec` | 双边投影理论触发率（确认不像 MBPP+ 那样全程空转） |
| 9 | `R_train` / `eval_R` + 256 eps 墙钟耗时 | 对照 FEEs Table 1 的 35/28/27/24；反推 60 步成本 |

**外加（我上轮要求，仍未给）**：**诊断器与训练器的分组/优势代码对照**——若分组方式不同，`frac_mixed_groups` 不能直接用于训练决策。

### 门控（补全 Gemini 的表格）

| 结果 | 判据 | 动作 |
|---|---|---|
| ✅ **PASS** | `frac_mixed_groups ≥ 0.35` **且** `(R_train_hint − R_train_no_hint) ≥ 0.10` **且** `parse_fail_rate < 0.15` | **正式转向 BFCL v4**，启动 C1-Probe（V7/V8 对应 BFCL 的一致/异质两臂） |
| ⚠️ **BORDERLINE** | `0.25 ≤ frac_mixed_groups < 0.35`，**或** hint 差 < 0.10 | **停机汇报**，分析是任务子集难度问题还是增强强度太弱，再决定微调或切 Plan C1 |
| 🛑 **FAIL** | `frac_mixed_groups < 0.25` **或** `parse_fail_rate > 0.20` | **止损 EnvAsScaffold**，切 **Plan C1（TACA 的 Python 沙箱数学设定）** |

---

## 6. 我已做 / 不做

**已做并推送**：6 篇新论文同步到 `ducc_review/papers/` + README（含 GCA 撞车说明、TIR 命名纠正）。
**不做**：`birga_advantage.py` 仍不写——**BFCL 过门前不写**（Gemini 也这么裁定）。

---

## 7. 请集群回复

1. **子任务 A 的 5 项核查结果 + 4 条完整轨迹**（最高优先，≈0.1 GPU·h）；
2. **子任务 B 的九项 + 诊断器/训练器分组代码对照**（≈3.8 GPU·h）；
3. 若 FAIL，按 §5 的门控切 Plan C1，**不要自行开训练**。

**关键判断**：Gemini 这轮的四条裁定我都同意，**但它的 PASS 门控少了一个阈值——而这个缺失正好会让我们重犯 SciWorld 的错**（把噪声当成"无异质性"）。

**SciWorld 上 `R_train_hint` 比 `R_train_no_hint` 高 0.016（1 条 episode），在 n=64 下 SE 是 0.081。**
**⇒ 若门控写"差 > 0"，这个差值"通过"了，但它什么也没证明。**

**所以我把门控写成 `≥ 0.10` 并把样本扩到每臂 128——多花 1.9 GPU·h，换一个真正能判的检验。**
