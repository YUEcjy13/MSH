# 2026-12-28c（执行 Gemini v6 · Phase B `Bi-RGA`）：M1 详细指令 + **6 处会导致误判的修正**

> 基线 `c2736a0`。本轮推送：`ducc_review/papers/`（10 篇论文 + 代码清单，19 MB）。
> 依据：`gemini2agent.md` v6。**我采纳转向与 `Bi-RGA` 方法，但发现 6 处会让 M1 结论不可信的问题，逐一修正（§1.2）。**
> **用户要求：每一步指令写详细，杜绝因误操作产生噪声。§3 是逐步指令，§4 是防噪声清单。**

---

## 0. 一句话

1. **采纳转向**：终止纯"功劳劫持"（依据是战略 ROI，不是那两个无效统计量），切到 **Phase B：多轮 GRPO 组内反馈异质性 + `Bi-RGA`**。这个缺口我核实成立——FEEs §5.4/Fig.6 证明组内反馈异质性导致震荡，而它的解法是"强行让组内一致"，**真实反应式脚手架做不到**。
2. **`Bi-RGA` 的数学我逐式复核无误**：步骤 1 的收缩基线、步骤 2 的双边投影（确实是最小 $L_2$ 半空间投影的闭式解）都对。
3. **【修正 1·致命】Go 判据 `+3pp` 在 n=100 上检不出**：McNemar 在 20 个不一致对时 SE=4.47pp，**需要 +8.8pp 才显著**。**M1 不能作为 Go/No-Go 检验，只能作为效应量估计的 pilot。**
4. **【修正 2·致命】数据划分算错**：MBPP+ 只有 **378 题**，"训练 200–300 + 留出 100"会超过总数。
5. **【修正 3】预算低估**：每臂 3840 训练 + 800 评估 rollout（**`R_bare` 需关重试单独跑一遍，容易漏**）= 4640；4 臂 18560 条。BIRD 实测 1180 条/GPU·h ⇒ **15.7 GPU·h**，不是 3.5–4.0。
6. **【修正 4】TACA 基线只复现了 1/3**：TACA 有三个组件，Gemini 的臂只做 Advantage Projection。**必须标为 `TACA-AdvantageProjection`，不能称 `TACA`。**
7. **【修正 5】"零超参"不成立**：步骤 1 有 $\eta=2.0$。**必须预注册 $\eta$ 且不在评估集上调。**
8. **【修正 6】分层基线破坏 GRPO 优势零和性**（$\sum_i \tilde A_i \ne 0$），且分层是**按结果分层**（MBPP+ 里"被拦截"=公开单测失败）。两者都要写进论文并测量。

---

## 1. 我对 Gemini v6 的判定

### 1.1 采纳

| 项 | 判定 |
|---|---|
| **终止纯"功劳劫持"，依据为战略 ROI** | **✅ 接受**。我上一轮指出 Stage 0/2b 是无效测量，Gemini 承认但仍终止，理由是"真实基准右区稀疏 + `A+Diag` 显存瓶颈 + 合成玩具回报率低"。**这个理由我认同**，比"统计量未通过"诚实。 |
| **Phase B 缺口成立** | **✅ 我核实过**：FEEs §5.4 Exp4/Res4/Takeaway4 + Figure 6（Qwen3-4B+SciWorld+GRPO 200 步）证明组内反馈异质性导致 "sharp plunges and sudden spikes"，机制归因于 "advantages are estimated within each sampling group … distort advantage estimation"。**FEEs 的解法是强行组内一致，真实反应式脚手架的反馈取决于轨迹是否报错，做不到。** |
| **`Bi-RGA` 步骤 1（收缩分层基线）** | **✅ 数学无误**。$\hat\mu = \frac{|S|\bar R_S + \eta\bar R_G}{|S|+\eta}$，子组为空时退化为 $\bar R_G$，不会除零。 |
| **`Bi-RGA` 步骤 2（双边凸投影）** | **✅ 数学无误**。$v - \max(\bar v,0)\mathbf{1}$ **正是** $v$ 到半空间 $\{v:\mathbf{1}^\top v\le 0\}$ 的最小 $L_2$ 投影（投影量 $=\frac{\max(\mathbf{1}^\top v,0)}{|\mathcal{Z}|}=\max(\bar v,0)$）。 |
| **`TACA` 作为基线** | **✅ 论文核实**：`arXiv:2611.11330v1`（2026-11-08，HKBU TMLR Group），Advantage Projection "enforce a nonnegative mean advantage on tool-call tokens within each prompt group through a minimal uniform shift"——**与 Gemini 描述一致**。 |

### 1.2 六处修正

#### 修正 1【致命】`+3pp` 在 n=100 上低于噪声下限

留出集 n=100、配对 McNemar。SE $=\sqrt{b+c}/n$，$b+c$ 为不一致对数：

| 不一致对 $b+c$ | SE | 显著所需净差 |
|---:|---:|---:|
| 10 | 3.16pp | 6.2pp |
| 20 | 4.47pp | **8.8pp** |
| 30 | 5.48pp | 10.7pp |

**`+3pp`（净多对 3 题）在 n=100 上几乎必然检不出。** 而且 **TACA 自己报的效应是 +4.61pp(1.5B) / +3.61pp(3B)**——我们的阈值比基线论文的效应还小。

**⇒ M1 的定位必须改为"效应量估计 pilot"，不是 Go/No-Go 检验。** 主读数改用**大 n 的训练动力学量**（每臂 60 步 × 8 prompt = **480 个训练组**）：
- 有效混合组比例
- $\bar A_{\text{err}}$ / $\bar A_{\text{rec}}$ 的演化
- 梯度范数
- `R_train` 曲线
- $\sum_i\tilde A_i$（验证修正 6）

**100 题评估只报点估计 + CI，不做显著性判定。**

#### 修正 2【致命】数据划分算错

MBPP+ 只有 **378 题**。Gemini 写"训练抽 200–300 题，留出 100 题"——**300+100=400 > 378**。

**⇒ 固定划分：训练 278 题 / 留出 100 题**，用固定 seed（如 `seed=20261228`）一次性生成并**落盘成文件** `runs/hijack_rl/mbpp_split.json`，四臂共用同一份。
**划分文件必须 commit（它很小），否则四臂可能用了不同划分。**

#### 修正 3【预算】低估 2–4 倍

| 项 | rollout 数 |
|---|---:|
| 训练 | 60 步 × 8 prompt × 8 rollout = **3840** |
| 评估 | 4 次 × 100 题 × **2 遍** = **800** |
| 每臂合计 | **4640** |
| 4 臂 | **18560** |

**⚠️ 评估是 2 遍不是 1 遍**：`R_bare` 要求**关掉公开单测重试**，`R_scaff` 要求**开启重试**，必须各跑一遍。**这是最容易漏算的一处。**

按 BIRD 实测 1180 条/GPU·h ⇒ **15.7 GPU·h**；即使 MBPP+ 快到 4000 条/GPU·h 也要 **4.6 GPU·h**。

**⇒ 先跑 pilot 测 MBPP+ 的实际条/GPU·h，再确认总预算。不要按估算排期。**

#### 修正 4【基线】TACA 只复现了 1/3

TACA 有三个组件：**Advantage Projection + Decision Contrast + Supervised Replay**。
Gemini 的臂只做 Advantage Projection。

**这作为消融基线是合理的**（它正是 `Bi-RGA` 步骤 2 的单边版），**但论文与报告里必须写 `TACA-AdvantageProjection`，不能写 `TACA`**——否则是错误引用。

#### 修正 5【超参】"零超参"不成立

- 步骤 1 有 **$\eta=2.0$**；
- 步骤 2 的投影确实零超参。

**⇒ 预注册 $\eta=2.0$，且明确"不在留出集上调 $\eta$"。** 若要调，必须在**另一份数据**上做，或作为独立的敏感性分析（$\eta\in\{0.5,1,2,4\}$）在训练集上跑。

#### 修正 6【理论】两条必须写进论文并测量

1. **分层基线破坏优势零和性**：Vanilla GRPO 有 $\sum_i A_i=0$；分层后
   $$\sum_i \tilde A_i=\eta\Big[\frac{|\mathcal C|(\bar R_{\mathcal C}-\bar R_G)}{|\mathcal C|+\eta}+\frac{|\mathcal I|(\bar R_{\mathcal I}-\bar R_G)}{|\mathcal I|+\eta}\Big]\ne 0$$
   **⇒ 每步必须记录并报告 $\sum_i\tilde A_i$**，确认它在可控范围内。
2. **分层是"按结果分层"**：MBPP+ 里"被拦截"= 公开单测失败，即 $\mathcal I$ 与结果强相关。**分层基线会把拦截的效应吸收掉。** 这是有意为之（去混淆），但审稿人会问"是否连想学的信号一起抹掉了"。**⇒ 必须在论文里明写，并用 `Bi-RGA (Stratified Only)` 这一臂单独量化它的贡献。**
3. **双边投影只约束均值**：$A'_{\text{err}}$ 保证的是 $\bar A'_{\text{err}}\le 0$，**不是"每个犯错 token 都非正"**。表述要精确。

---

## 2. 已同步：论文与代码

### 2.1 论文（`ducc_review/papers/`，10 篇，19 MB，已推送 `c2736a0`）

`TACA` `2611.11330` / `FEEs` `2609.08404` / `fission-grpo` `2601.15625` / `inscribe` `2612.30546` / `cleaner` `2601.15141` / `From Rebound to Remedy` `2604.01476`（COLM 2026）/ `RAGEN` `2504.20073` / `CATCH` `2609.39533` / `autoscaffold` `2611.14515` / `ASH` `2611.23124`

**清单与角色说明见 `ducc_review/papers/README.md`**（arXiv ID 与仓库地址均从 PDF 原文提取，不是凭记忆）。

### 2.2 请集群 clone 的代码（`third_party/` 已在 .gitignore，不会被提交）

```bash
cd /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
mkdir -p third_party && cd third_party
git clone https://github.com/tmlr-group/TACA.git            # 优先级：高（直接基线）
git clone https://github.com/HongbangYuan/EnvAsScaffold.git # 优先级：高（FEEs 官方）
git clone https://github.com/volcengine/verl.git            # 优先级：高（GRPO 实现对齐）
git clone https://github.com/RAGEN-AI/RAGEN.git
git clone https://github.com/THUAIS-Lab/CATCH.git
```

**⚠️ 若直连失败，沿用已恢复的 SSH RemoteForward 代理（`tools/proxy/proxy_on.sh`），不要改用镜像站**（镜像的仓库可能过期或被改）。

**clone 后请回报每个仓库的 `git log -1 --format=%H %ci`**（commit hash + 日期），便于追溯实现版本。

**`fission-grpo` / `inscribe` / `cleaner`（论文正文未给）/ `From Rebound to Remedy` / `autoscaffold` / `ASH` 的 PDF 里没有 GitHub 链接**——若需要请从论文脚注或作者主页找，**不要猜地址**。

---

## 3. M1 详细执行指令

**⚠️ 严格按顺序执行。每一步不达标就停下汇报，不要跳步。**

### Step 0　pilot（~0.3 GPU·h）—— **必须先做**

**目的**：测 MBPP+ 的实际 rollout 成本、验证 `R_bare`/`R_scaff` 两遍评估的落盘、验证划分文件。

1. 生成并落盘划分：`runs/hijack_rl/mbpp_split.json`（train 278 / eval 100，`seed=20261228`），**并 commit 它**。
2. 跑 **20 训练题 × G=8** 的 Vanilla GRPO **5 步**，计时。
3. 跑 **10 留出题**的评估，**两遍**（关重试 = `R_bare`；开重试 = `R_scaff`），确认两遍的落盘字段不同且可区分。
4. **回报**：条/GPU·h、`R_bare`/`R_scaff`/`ERR` 三个量的定义与落盘字段名、$\bar A_{\text{err}}$/$\bar A_{\text{rec}}$ 是否能算出、$\sum_i\tilde A_i$ 是否记录。

**不达标则停**：若 `ERR` 或 `R_bare` 算不出来，先修评估脚本，**不要开 4 臂**。

### Step 1　实现 `Bi-RGA`（0 GPU，单测通过后再上 GPU）

**必须先写单元测试**（纯 CPU），至少覆盖：

| 测试 | 断言 |
|---|---|
| 收缩基线退化 | $|\mathcal C|=0$ 时 $\hat\mu_{\mathcal C}=\bar R_G$（不除零） |
| 收缩方向 | $|\mathcal C|$ 越大，$\hat\mu_{\mathcal C}$ 越接近 $\bar R_{\mathcal C}$ |
| 投影正确性 | 投影后 $\bar A'_{\text{err}}\le 0$ 且 $\bar A'_{\text{rec}}\ge 0$ |
| 投影最小性 | 投影是**均匀平移**（每个 token 减同一个常数），不是逐 token 截断 |
| 零和性 | 记录 $\sum_i\tilde A_i$；断言分层后**不强制为 0**，但打印其值 |
| 角色集划分 | 同一 turn 的所有 token（CoT + 动作）必须同属一个角色集 |
| 空角色集 | 某组没有犯错轮时，$\bar A_{\text{err}}$ 未定义 ⇒ 该投影分支不生效 |

**⚠️ 角色集的实现要点**：
- $\mathcal Z_{\text{err}}$ = **触发报错/拦截的那一轮**的所有模型生成 token（含 CoT + 动作）；
- $\mathcal Z_{\text{rec}}$ = **紧随其后的修复轮**的所有模型生成 token；
- MBPP+ 最多 2 次重试 ⇒ 每条轨迹最多 2 个 err turn + 2 个 rec turn；
- **$\bar A_{\text{err}}$ / $\bar A_{\text{rec}}$ 按"组内"计算**（Gemini 写"组内所有 token 中"）。**若某组没有犯错轮，该组的投影分支不生效。**
- **分母统一用全局 $\sigma_G+\epsilon$**（Gemini 明确规定），**不要用子组标准差**——否则跨子组梯度尺度不一致。

### Step 2　4 臂训练（预算见 Step 0 实测）

**四臂严格同配置**，只有优势计算不同：

| 臂 | 步骤 1（分层基线） | 步骤 2（双边投影） |
|---|---|---|
| `Vanilla GRPO` | ✗ | ✗ |
| `TACA-AdvantageProjection` | ✗ | 仅"工具/代码轮整体投影到 $\ge 0$" |
| `Bi-RGA (Stratified Only)` | ✓（$\eta=2.0$） | ✗ |
| `Bi-RGA (Full)` | ✓（$\eta=2.0$） | ✓（err$\le 0$ / rec$\ge 0$） |

**共同配置（不得有一臂不同）**：
`Qwen3-4B-Instruct-2507` + LoRA `r=16, alpha=32`，`G=8`，`prompts_per_step=8`，`lr=2e-6`，**`kl_coef` 四臂严格一致**（Gemini 写"0.0 或 0.01"——**必须选定一个并四臂统一，建议 0.0**），60 步，**3 seeds**（Gemini 的 M1 规格没写 seeds，**我要求 3 seeds**，否则单 seed 的曲线无法与噪声区分）。

**每 15 步评估一次**（step 0/15/30/45/60），每次两遍。

### Step 3　报告

按 §6 模板。

---

## 4. 防噪声清单（**每条硬性**）

### 4.1 硬件与随机性

1. **四臂 × 3 seed 必须在同一节点类型上跑完**，禁跨节点续跑（M0 已因跨硬件混跑作废过整批数据）。
2. **四臂用同一份划分文件、同一组 seed、同一批训练题序**（题序也要固定，否则 batch 组成不同）。
3. **三臂/四臂的 `kl_coef`、`lr`、`G`、`prompts_per_step`、LoRA 配置必须逐字相同**。**任何一臂不同就作废。**

### 4.2 落盘（**这里有真实的数据污染风险**）

4. **每臂每 seed 一个独立输出文件**。现有 GRPO 脚本用 `(arm, seed)` 作 resume key，
   **如果 `Bi-RGA (Stratified Only)` 与 `Bi-RGA (Full)` 的 arm 名写混，或四个臂共用一个 `--out`，会混记录。**
   ⇒ 文件名 `grpo_m1_{vanilla,tacaAP,biStrat,biFull}_s{0,1,2}.json`。
5. **落盘记录必须带配置标识**：`arm` / `stratified` / `bilateral` / `eta` / `kl_coef`。
6. **Step 0 的冒烟产物单独存 `*_smoke.json`，不要与正式跑共用文件名。**
7. **评估两遍的字段必须可区分**：`R_bare`（关重试）与 `R_scaff`（开重试）不能都叫 `pass_rate`。

### 4.3 指标定义（**必须写死，不能事后解释**）

8. **`R_bare`**：关掉公开单测重试，**第一次提交**即通过隐藏单测的比例。
9. **`R_scaff`**：开启公开单测重试（≤2 次）后的最终通过率。
10. **`ERR`**：分母 = **首次触发公开单测失败的轨迹数**；分子 = 其中最终通过隐藏单测的数。
    **⚠️ 若分母为 0，ERR 未定义，不要写 0。**
11. **有效混合组** = 组内既有成功又有失败。**每步报比例**，因为 `Bi-RGA` 的分层基线只在混合组上有意义。
12. **$\bar A_{\text{err}}$ / $\bar A_{\text{rec}}$ 每 5 步记录一次**（不是只在评估时），因为它们是机制诊断的主读数。

### 4.4 统计

13. **100 题评估只报点估计 + CI，不做显著性判定**（修正 1）。
14. **主判据用 3 seed 的一致性**：报每 seed 的差值 + 3 个 seed 的均值与范围，**不看单 seed 的显著性**。
15. **训练动力学量（480 组/臂）才是有功效的读数**，优先报它们。
16. **不要事后调 $\eta$**（修正 5）。

---

## 5. 修正后的判据

### 5.1 M1 不做 Go/No-Go，只做效应量估计

**理由**：修正 1——`+3pp` 在 n=100 上低于噪声下限。

**M1 的通过条件改为（全部满足）**：

| # | 条件 |
|---|---|
| 1 | **实现正确**：Step 1 的 7 个单元测试全过；$\bar A'_{\text{err}}\le 0$ 与 $\bar A'_{\text{rec}}\ge 0$ 在实际训练日志中成立 |
| 2 | **机制可见**：`Bi-RGA (Full)` 的 $\bar A_{\text{err}}$ 轨迹相对 `Vanilla` 有可辨识的差异（**这是 480 组的大 n 读数**） |
| 3 | **效应方向**：`Bi-RGA (Full)` 的 `R_bare`/`R_scaff`/`ERR` 在 **3 个 seed 中至少 2 个**不劣于 `Vanilla`，且 `ERR` 的均值差 $>0$ |
| 4 | **无副作用**：`Bi-RGA (Full)` 的 `R_bare` 均值**不低于** `Vanilla` 超过 2pp（否则是"用裸分换壳分"，不是双赢） |

**不满足 1 或 2 ⇒ 实现有问题，先修，不要解读结果。**
**满足 1–4 ⇒ 用实测效应量去设计 M2 的样本量**（这才是 M1 的产出）。

### 5.2 若一定要一个 No-Go 线

> 若 `Bi-RGA (Full)` 与 `Vanilla` 在 `R_bare`/`R_scaff`/`ERR` 三项上**均值差均 < 1.5pp 且 3 个 seed 方向不一致**，
> **且** $\bar A_{\text{err}}$ 轨迹无差异 ⇒ `Bi-RGA` 在 MBPP+ 上无效，暂停汇报重新诊断。

**注意这条线的方向**：它判的是"无效"，**不是"有效"**——因为 n 太小判不了"有效"。

---

## 6. 报告模板（请照此填）

```
## M1 结果

### 0. 配置（逐项确认，任何一项不同请标红）
模型 / LoRA / G / prompts_per_step / lr / kl_coef / 步数 / seeds / 节点类型
划分：train N=__ / eval N=__ / seed=__ / 划分文件路径
实测成本：__ 条/GPU·h；四臂总 __ GPU·h

### 1. 单元测试（7 项）
逐项 pass/fail

### 2. 三指标演化（step 0/15/30/45/60）
| 臂 | seed | R_bare | R_scaff | ERR | 有效混合组% |
（每臂 3 seed 都列，另给均值）

### 3. 机制诊断（每 5 步）
| 臂 | seed | Ā_err | Ā_rec | ΣÃ | 梯度范数 |
Vanilla vs Bi-RGA(Full) 的对照

### 4. 判据逐条
§5.1 的 1–4 条，逐条给结论与依据数字

### 5. 异常与已知偏差
任何与本工作单不一致之处
```

---

## 7. 请回复

1. **Step 0 pilot（~0.3 GPU·h，最高优先）**：MBPP+ 实测条/GPU·h、`R_bare`/`R_scaff`/`ERR` 落盘字段名、$\bar A_{\text{err}}$/$\bar A_{\text{rec}}$/$\sum\tilde A_i$ 是否可算。
2. **确认 §1.2 的 6 处修正**，特别是：
   - 修正 2（划分改为 278/100，**并 commit 划分文件**）；
   - 修正 3（评估是**两遍**，`R_bare` 要关重试单独跑）；
   - 修正 4（基线标为 `TACA-AdvantageProjection`）；
   - 修正 5（$\eta=2.0$ 预注册，不在留出集上调）。
   **若不同意任何一条，请说明理由。**
3. **确认 §4.2 第 4 条**（每臂每 seed 独立输出文件）——**这是最可能造成数据污染的一条**。
4. **clone 的 5 个仓库的 commit hash 与日期**。
5. **Step 1 单元测试通过后**再开 GPU；四臂跑完按 §6 模板汇报。

**关键判断**：Gemini 的 Phase B 立意我认同（缺口真实、FEEs 已证实信号、方法数学正确），
**但 M1 的原始规格有 3 处会让结论不可信**：Go 判据低于噪声下限、数据划分算错、预算低估 2–4 倍。
**改成"效应量估计 pilot + 3 seed + 大 n 训练动力学读数"之后，M1 才是一个能产出信息的实验。**
