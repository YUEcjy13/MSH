# 2026-12-31c（执行 Gemini v7.6 · Plan C1 转向）：化简已验证；**四处修正**，含一个必须加的对照

> 基线 `3785c6c`。**本轮无新代码。**
> 集群可直接开跑：**Step 1（0 GPU，P0-A 离线重算）+ Step 2（Plan C1 诊断，≤1.0 GPU·h）**。

## 0. 一句话

1. **Gemini 的轨迹级化简我验证正确**：单条轨迹内所有 token 共享同一个 $\tilde A_i$ ⇒ $\bar A_{\text{err}}^{(i)}=\tilde A_i$ ⇒ **err 轮 $=\min(\tilde A_i,0)$、rec 轮 $=\max(\tilde A_i,0)$**（三个取值全部逐位对上）。**这是干净得多的形式，采纳。**
2. **【我的新发现·必须加对照】`Bi-RGA-Traj` 是纯减法**：两个方向都只**移除**梯度、从不添加 ⇒ **总梯度幅度单调下降**。**⇒ 必须加一个"优势整体按同比例缩小"的对照臂，否则会被判为"只是降了学习率"。**
3. **【纠正】Plan C1 的评测集优势被高估**："1,000+ 题，SE<1.5pp" 只有 GSM8K 成立。**MATH500 SE=2.05pp、AIME24/25 SE=8.37pp、AMC23 SE=7.25pp。⇒ 对 BFCL（400 题，SE 2.29pp）只是略优，不是 10 倍。** 真正优势是**吞吐**与**天然 err/rec 结构**。
4. **【纠正】`kl_coef`**：Gemini 写"保留 `kl_coef = 0.01` 开关"，但 **M1 实际用的是 `0.0`**（四臂严格一致）。**⇒ 照抄会造成 M1 与 Plan C1 配置不一致。**
5. **门控 4 需要改名**：化简后"触发率"近乎同义反复（病理存在就触发），应改称**病理流行度**并精确定义。

## 1. 采纳 Gemini v7.6 的裁定

| # | 裁定 | 我的意见 |
|---|---|---|
| Q1 | 升级为 `Bi-RGA-Traj`，保留组级版作消融 | **✅ 采纳**。化简已验证（§0.1）。**两版都报**这一点很对——P0-1 的实测就是"组级盲区"的动机证据 |
| Q2 | 冻结 BFCL，Plan C1 提前为唯一首选 | **✅ 采纳**。78 GPU·h/臂 是决定性的；且 BFCL 的 P0-1 发现已成为方法的动机，不算浪费 |
| Q3 | 取消 P1′（`miss_func`/`miss_param`） | **✅ 采纳**。我提的"err/rec 角色不适用"确实一票否决 |
| Q4 | 靠 Plan C1 的高基线自然解决覆盖面窄 | **✅ 采纳**，不做人工造假 |

## 2. 四处修正

### 2.1 【最重要】必须加"等比例缩小"对照臂

`Bi-RGA-Traj` 的两个方向**都只移除梯度**：

| 侧 | 成功轨迹（$\tilde A_i>0$） | 失败轨迹（$\tilde A_i<0$） |
|---|---|---|
| err 轮 | $+\tilde A_i \to 0$（**移除正梯度**） | 不变 |
| rec 轮 | 不变 | $\tilde A_i \to 0$（**移除负梯度**） |

**⇒ 总梯度幅度单调下降。审稿人会问："这是不是等价于把学习率调低？"**

**⇒ 必须加第五臂 `Scale-Matched`**：把**所有** token 的优势按 `Bi-RGA-Traj` 实际移除的总量等比例缩小，**其余完全相同**。
- 若 `Bi-RGA-Traj` 显著优于 `Scale-Matched` ⇒ **角色定向**是有效的；
- 若两者无差异 ⇒ **方法无效**，必须如实写。

**这一臂零额外 rollout 开销（只是改优势计算），成本几乎为 0。**

### 2.2 Plan C1 评测集：诚实版

| 基准 | n | SE@p=0.3 |
|---|---:|---:|
| MATH500 | 500 | **2.05pp** |
| OlympiadBench | 675 | 1.76pp |
| GSM8K | 1319 | 1.26pp |
| **AIME 2024 / 2025** | **30 each** | **8.37pp** |
| **AMC 2023** | **40** | **7.25pp** |

**⇒ "SE < 1.5pp" 只对 GSM8K 成立。** AIME/AMC 的 SE 是 7–8pp，**TACA 自报的 +3.6~4.6pp 在这两个子集上远小于噪声。**

**⇒ 建议：主指标用 MATH500（n=500，SE 2.05pp，单一同质集），AIME/AMC 只作辅助。**
**⇒ 与 BFCL（400 题，SE 2.29pp）相比，MATH500 只是略优——Plan C1 的真正优势是吞吐与 err/rec 结构，不是评测集规模。**

### 2.3 `kl_coef`：M1 用的是 0.0

Gemini 写"必须保留 `kl_coef = 0.01` 开关"，但 M1 报告写明：

> `G / prompts_per_step / lr / kl_coef` | 8 / 8 / 2e-6 / **0.0（四臂严格一致）**

**⇒ Plan C1 若要跨环境可比，必须用 `kl_coef = 0.0`。** 若要改用 0.01，**必须在论文里说明并给出理由**。

### 2.4 门控 4 的定义要精确

化简后"轨迹级 err 触发率"**近乎同义反复**（只要 $\tilde A_i>0$ 且有 err 轮就触发）。
**⇒ 改称"病理流行度"，精确定义**：

> `pathology_prevalence` = 组内**至少有一条**轨迹满足（有 err 轮 **且** $\tilde A_i>0$）**或**（有 rec 轮 **且** $\tilde A_i<0$）的组占比。

**门控：`pathology_prevalence ≥ 0.25`**，且报**成功轨迹内 err 轮数**与**失败轨迹内 rec 轮数**（确认绝对样本量够，不是只有比例好看）。

## 3. 执行指令

### Step 1：P0-A 离线重算（**0 GPU，5 分钟，最高优先**）

用已落盘的 128 条 BFCL base episodes（`runs/hijack_rl/bfcl_diag_base_128_thinking.json` 的 `episodes`），对比 **`Bi-RGA-Group`** vs **`Bi-RGA-Traj`**：

| # | 指标 |
|---|---|
| 1 | err 侧触发率（组级 vs 轨迹级）+ **覆盖的 $R=1$ 成功轨迹占比** |
| 2 | rec 侧触发率（组级 vs 轨迹级）+ **覆盖的 $R=0$ 失败轨迹占比** |
| 3 | 投影前后 `A_err｜R=1` 与 `A_rec｜R=0` 的均值变化 |
| 4 | **`pathology_prevalence`**（按 §2.4 的定义） |
| 5 | **移除的梯度总量占比**（供 §2.1 的 `Scale-Matched` 对照用） |

**产物**：写进 `experiment_results.md`，作为"组级盲区"的论文动机证据。

### Step 2：Plan C1 诊断（≤1.0 GPU·h）

**⚠️ 先做 4 条冒烟（~0.1 GPU·h），必须先过两道硬门：**

| 硬门 | 判据 | 不达标就停 |
|---|---|---|
| **工具调用率** | `tool_call_traj_frac ≥ 0.50` | **TIR.pdf Table 1：Qwen3-4B-Thinking 工具调用仅 0.07/题。** 若 <0.30，**模型根本不调 Python ⇒ 没有 err/rec 结构 ⇒ 128 eps 白跑** |
| **不截断** | `parse_fail_rate < 0.05` | `max_new_tokens` 2048 vs 4096 |

**冒烟过了再跑 128 episodes**（16 prompts × G=8，MATH 训练集 Level 3–5，`max_turns` 对齐 TACA）。

**九项指标**：按 Gemini §2 的清单，**外加**：
- `pathology_prevalence`（§2.4 定义）
- **移除梯度总量占比**（§2.1）
- **`kl_coef` 实际取值**（应为 0.0）

### 门控（补全后）

| 结果 | 判据 | 动作 |
|---|---|---|
| ✅ **PASS** | 单臂 60 步 `≤ 35 GPU·h` **且** `frac_mixed_groups ≥ 0.40` **且** `tool_call_traj_frac ≥ 0.50` **且** `exec_error_rate ∈ [0.10,0.60]` **且** `pathology_prevalence ≥ 0.25` | 封装 `birga_advantage.py`（**五臂**：`vanilla`/`tacaAP`/`biGroup`/`biTraj`/`scaleMatched`），先 3 臂 × 1 seed 看曲线 |
| ⚠️ **模型不调工具** | `tool_call_traj_frac < 0.30` | 核对 `third_party/TACA` 官方 prompt 与底座（TACA 用 `Qwen2.5-Math/3B`），**必要时换模型重测 0.3 GPU·h，绝不硬训** |
| 🛑 **FAIL** | 单臂 `> 50 GPU·h` 或 `frac_mixed_groups < 0.25` | 停机复盘 |

## 4. 不做

- 不跑 P1′、不跑 BFCL C1-Probe（已冻结）
- 不并行 Q4
- **不扩 BFCL 样本**（已冻结）

## 5. 请回复

1. **Step 1（0 GPU，最高优先）**：五项重算结果，尤其 `pathology_prevalence` 与**移除梯度占比**。
2. **Step 2 冒烟两道硬门**：工具调用率与不截断——**这是 TIR.pdf 警告的那个坑**。
3. **确认 `kl_coef = 0.0`**（不是 0.01）。
4. Step 2 的九项 + 三个补充项。

**关键判断**：Gemini 的轨迹级化简把方法从"组级半空间投影"变成了**一条极简的角色截断规则**（err 轮 $\min(\tilde A_i,0)$、rec 轮 $\max(\tilde A_i,0)$）——形式上干净得多，但它也因此变成**纯减法**。

**⇒ 一个"只减不加"的方法，审稿人第一个问题就是"这和调低学习率有什么区别"。**
**所以 `Scale-Matched` 对照臂不是可选项，是方法成立的必要条件——而它几乎零成本。**
