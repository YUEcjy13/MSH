# 真实开源环境转向与完整实验执行手册（gemini2agent v3.1 · H100 升级版）

> **致项目外置大脑（Claude）与集群执行端**：\
> 经过审慎评估，我们**正式叫停所有自造合成环境**（不再开发 `policy_router_guard`，不再魔改假 4 表 `sql_env.py`）。自造合成题效率低、规模小、易被审稿人质疑“为了公式硬凑玩具题”。\
> 本手册将实验全面迁移至**规范、公认、零 Docker、高确定性的真实开源基准 + 真实开源反应式脚手架**，并直接复用 `Open-CLEANER` 与 `TACA` 的官方开源代码作为对照与工程参考。\
> **算力策略升级**：集群 `gpuB` 的 **H100 (80GB)** 可用（一次一张，合理规划使用）。**核心原则：以把实验和机制验证扎实为第一优先级，在直接影响 RL 信号质量、样本统计功效和跨规模说服力的配置上绝不缩水**；同时做好分级用卡，不把 H100 浪费在脚本 debug 上。

---

## 1. 必须立刻纠正的 4 个历史实验与概念错误

在启动任何新实验前，请先将以下 4 条纠偏写入本轮所有脚本与分析纪律中：

1. **纠偏 ①：严禁 `G = 1` 做预检（`pilot9/10/11` 的统计假信号）**

   * **错误回顾**：`pilot11` 用 `n=10, G=1` 把 5 道全对的简单题和 5 道全错的退款题混在一起算出了 $\sigma = 0.50, C_{\text{hijack}} = -1.60$。但 GRPO 是在**单题内部的 $G$ 条 rollout 之间**算均值和标准差的——如果每道题自身是全对或全错，真实 GRPO 里这些题的 $\sigma_G = 0$，根本不产生梯度。
   * **修正铁律**：所有 Step-0 预检**必须使用 `G = 4`（推荐 `N = 80 题 × G = 4 = 320 条轨迹`，保证足够窄的 Wilson CI）**，所有核心量（$p_{\text{rescue}}, p_{\text{clean}}, \bar R_G, \sigma_G, C_{\text{hijack}}$）**必须按单题组内计算并专门汇报“有效混合组比例（$0 < \bar R_G(x) < 1$ 的题目占比）”**。

2. **纠偏 ②：彻底作废“$H_{\text{pre}}$ 与 $H_{\text{post}}$ 信息逐字一致”原则**

   * **错误回顾**：强制两者信息逐字一致，导致 $H_{\text{pre}}$ 提前拿走了全部隐藏信息，$R(H_{\text{post}})$ 在逻辑上永远追不上 $R(H_{\text{pre}})$。
   * **修正铁律**：**反应式脚手架能看到具体错误并给出定向诊断，是其固有特征，而非实验混淆**。
     * $H_{\text{pre}}$：事前通用规则/检查清单（不知道模型会在哪错）；
     * $H_{\text{post}}$：事后拦截器，看到具体错误后给出定向诊断与修复提示（**不得直接给最终答案**）。
     * **审稿人防守**：我们在起点给了 $H_{\text{post}}$ 更高的信息优势与更高的 Step-0 推理分（$R(H_{\text{post}}) > R(H_{\text{pre}})$），结果跑完 GRPO 脱壳后，$H_{\text{post}}$ 训出来的裸模型反而输给 $H_{\text{pre}}$——这让“推理期帮最大、训练期伤最狠”的悖论**更具说服力**。

3. **纠偏 ③：多轮/变长轨迹下以 $\bar m_{\text{err}}^+ - \bar m_{\text{err}}^-$ 与实测 $C_{\text{hijack}}$ 为准**

   * 单次等长拦截时等价于 $p_{\text{rescue}} > p_{\text{clean}}$；多轮多次拦截或变长轨迹时，在预检与训练日志中**直接记录并汇报** $\bar m_{\text{err}}^+$（成功轨迹平均被拦截错误 token 数）、$\bar m_{\text{err}}^-$（失败轨迹平均被拦截错误 token 数）以及实测聚合信用 $C_{\text{hijack}} = \frac{1}{N}\sum_i m_i^{\text{err}} A_i$。

4. **纠偏 ④：对齐 3 篇 2026 年贴身文献的准确结论（采纳你的核查结果）**

   * **`2611.06483`**：确立 **Error Recovery 是多轮 Agentic RL 的核心收益** $\Rightarrow$ 作为“RGA 保留报错自救、而 CLEANER-SAAR 消除 error-recovery loops 等于砍掉核心增益”的最强外部背书。
   * **`2609.08404` (FEEs)**：竞争性正面结果（声称反馈环境能内化） $\Rightarrow$ 作为正面对比对象，用 $p_{\text{rescue}} - p_{\text{clean}}$ 符号与组内反馈一致性解释何时内化、何时劫持。
   * **`2601.15625` (Fission-GRPO)**：直接竞品（失败轨迹裂变重采，同报 Accuracy 与 Error Recovery Rate） $\Rightarrow$ 列入 Phase 1/2 基线对照。

---

## 2. 真实开源基础设施、数据集与下载清单

### 2.1 必下参考代码库（立刻 `git clone` 到 `third_party/` 目录精读与复用）

| 仓库 | 下载地址 | 用途 |
| :--- | :--- | :--- |
| **Open-CLEANER** | `https://github.com/Tianshi-Xu/Open-CLEANER` | 精读 SAAR 回滚与 RadixAttention 逻辑重算实现、70/30 混合比例、以及 Appendix C 崩溃设置，作为本文最核心的对比基线实现参考 |
| **TACA** | `https://github.com/tmlr-group/TACA` | 精读 MT-GRPO 聚合工具信用 $C_{\text{tool}}$ 的精确统计脚本、Advantage Projection 实现以及 `kl=0` 训练配方，用于复刻双相图左区对照 |

### 2.2 两大主力真实基准 + 真实反应式脚手架（零 Docker、纯 Python、毫秒级确定性奖励）

优先并行对 **轨道 A（真实 SQL 代理）** 和 **轨道 B（真实 Coding 代理）** 做 Step-0 真实体检，哪个先稳定进入劫持右区（或两者皆进），就以它为主力开训：

#### 轨道 A（🏆 迁移成本最低，直接复用 `sql_env.py` SQLite 链路）：**BIRD-SQL + PV-SQL 风格规则验证拦截器**

* **数据集与下载**：
  * 官方主页：`https://bird-bench.github.io/`
  * HuggingFace 轻量起步（先下 Mini-Dev 500 题做 Step-0 体检，正式训练用 BIRD Train 9,428 题 + Dev 1,534 题）：`https://huggingface.co/datasets/birdsql/bird_mini_dev`
* **模型匹配度**：本地已有 `Qwen3-4B-Instruct-2507`（裸跑 EX 约 45%–50%）与 `Qwen3-8B`（约 55%–60%），正中 GRPO 梯度方差最饱满的 30%–70% 黄金区间。
* **双档真实反应式脚手架对比（直接画出真实世界双相图！）**：
  * **$H_{\text{post}}^{\text{weak}}$（原生报错回显，预期落入 TACA 左区）**：仅返回 SQLite 原始报错字符串（`OperationalError` 等），不给任何额外诊断。
  * **$H_{\text{post}}^{\text{strong}}$（PV-SQL 三层确定性规则拦截器，预期跨入功劳劫持右区）**：
    1. **Syntax Check**：执行前用 `EXPLAIN` 拦截语法/表名/列名错，返回具体出错的列名及对应表的真实字段列表；
    2. **Execution Check**：拦截运行时异常或**返回空集 / 全 NULL** 的异常查询，提示检查过滤条件值格式（如日期格式、大小写）；
    3. **Rule-Based Constraint Check**：用确定性正则/关键词从问题中提取显式约束（如 `highest/top` $\to$ `ORDER BY ... DESC LIMIT`，`average` $\to$ `AVG`，`distinct/unique` $\to$ `DISTINCT`），拦截漏掉约束的 SQL 并返回具体违背项，允许重试（$K \le 3$）。
  * **$H_{\text{pre}}$（事前通用提示）**：在 System Prompt 中给出通用的 SQL 编写与约束检查规范（不针对具体错误）。

#### 轨道 B（🔥 最贴合 Coding Agent + 直接头对头打 CLEANER / TACA）：**MBPP+ / KodCode + 公开单测 & Linter 门禁**

* **数据集与下载**：
  * **MBPP+ (EvalPlus)**：`pip install evalplus` 或 HuggingFace `https://huggingface.co/datasets/evalplus/mbppplus`（378 题，带公开样例单测 + 严格隐藏边界单测，适合快速体检与评测）。
  * **KodCode**（大规模正式训练集，零泄露）：HuggingFace `https://huggingface.co/datasets/KodCode/KodCode-V1`（按难度筛选 2,000–3,000 道带多条 unit tests 的 Python 题，前 2 条作公开单测，剩余作隐藏终局奖励 $R$）。
* **真实反应式脚手架（$H_{\text{post}}$）**：
  * 提交代码前，脚手架自动运行 **AST/语法检查 + 2 条公开单测**；
  * 若失败则拦截提交，返回具体 failing assertion 与 traceback 逼模型重写（$K \le 3$）；
  * 若通过则放行提交，由**隐藏边界单测**判定终局二值奖励 $R \in \{0, 1\}$。
  * *天然满足三路互斥*：一次全过（`good`）/ 挂公开单测被拦住重写（`caught`）/ 过公开单测却挂隐藏边界（`silent`）。

#### 轨道 C（Phase 2 工具调用泛化，备选）：**BFCL v3/v4 Multi-Turn + AgentSpec**

* **BFCL 下载**：`https://github.com/ShishirPatil/gorilla`（`berkeley-function-call-leaderboard`）
* **AgentSpec 下载**：`https://github.com/haoyuwang99/AgentSpec`（ICSE 2026 开源运行时规则拦截器，直接提供 `llm_self_examine` 拦截重试机制）。

### 2.3 分级硬件调度与不缩水 RL 训练配置（A6000/L20 + 单卡 H100 80GB）

为了既把 H100 用在刀刃上、又绝不因过度省卡导致 RL 信号失真或样本量不足，采用以下**两级用卡与标准顶会配置**：

| 任务类型 | 指定卡型 | 核心训练 / 推理配置（不缩水标准） |
| :--- | :--- | :--- |
| **脚本调试 / 烟测 / Step-0 体检 / 独立评测** | **A6000 (48GB) / L20** | vLLM 并发推理，`temperature = 1.0`（训练体检）或 `0.6`（评测），绝不把 H100 浪费在 debug 上 |
| **正式 RL 训练（M1–M3 主实验 & 跨模型）** | **单卡 H100 (80GB, `gpuB`)** | 充分利用 HBM3 高带宽与 80GB 显存，**直接对齐顶会 GRPO 黄金超参**：<br>• **Rollout 批量**：`prompts_per_step = 16`, `G = 8`（**128 条轨迹/步**，直接对齐 Harness Scaling / CLEANER 标准，方差远低于 64 条/步）<br>• **训练步数**：**120–150 步**（确保完整收敛与相变充分展开）<br>• **参数更新**：`bf16` + 高秩 **LoRA (`r=32, alpha=64`, all-linear)**（若单卡 H100 跑 4B 全参数 + `vLLM sleep mode` 显存/速度均无压力，可优先用**全参数 GRPO**，彻底堵死审稿人“LoRA 容量受限”的挑刺！）<br>• **上下文长度**：保留完整多轮历史（`max_model_len = 16k`），不做粗暴截断<br>• **优化器**：`lr = 2e-6`（4B）/ `1e-6`（7B/8B），clip `(0.20, 0.28)`，`kl_coef = 0.0` 主跑并附 `0.01` 消融 |

* **RL 框架选型**：
  * 优先复用项目现有 `vLLM` rollout + PyTorch GRPO 训练管线（只需在 advantage 矩阵上加 1 行 `intercepted[i, t]` 门控，零迁移风险）；
  * 若需原生 `vLLM sleep mode` + 全参数/高秩 LoRA 高速异步 rollout，可选用 `veRL`（`https://github.com/volcengine/verl`）或 `verifiers`（`https://github.com/willccbb/verifiers`）。

### 2.4 本地已有模型（H100 80GB 全部可直接跑完整 RL）

* 主模型：`Qwen3-4B-Instruct-2507`
* 跨规模：`Qwen3-8B`（H100 80GB 单卡直接跑完整 LoRA GRPO，无需妥协）
* 跨家族：`Mistral-7B-Instruct-v0.3`（H100 80GB 单卡直接跑完整 LoRA GRPO）

---

## 3. 分阶段实验节奏、算力预算与强制汇报节点

| 阶段 | 时间节奏 | 算力预估与卡型 | 核心目标 | 强制汇报节点 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | Day 1–2 | \~3–4 GPU·h (**A6000/L20**) | Clone 参考库 + 下载 BIRD & MBPP+/KodCode + **真实基准 Step-0 体检（`N=80, G=4`）** | **🚩 M0（Go/No-Go）** |
| **Phase 1** | Day 3–6 | \~30–40 GPU·h (**单卡 H100**) | 在过门的真实主基准上跑 `Qwen3-4B` **8 臂高配 GRPO（128 rollouts/step × 120–150 步）+ 消融** | **🚩 M1（主结果）** |
| **Phase 2** | Day 7–10 | \~20–28 GPU·h (**单卡 H100**) | 第二真实基准泛化 + **`Fission-GRPO` 基线** + **真实世界双相图**（含 AppWorld 4B 0-GPU 左区锚点） | **🚩 M2（跨环境）** |
| **Phase 3** | Day 11–14 | \~25–35 GPU·h (**单卡 H100**) | 跨模型完整 RL（`Qwen3-8B` & `Mistral-7B`）+ **核心 4 臂 3-Seed 统计收尾** | **🚩 M3（定稿审计）** |

### Phase 0 详细步骤（Day 1–2，A6000/L20，约 3–4 GPU·h）

1. **代码与数据准备（0 GPU）**：
   * `git clone https://github.com/Tianshi-Xu/Open-CLEANER` 与 `https://github.com/tmlr-group/TACA` 到 `third_party/`，重点核对 `TACA` 的 `C_tool` 统计与 `CLEANER` 的 SAAR 回滚实现。
   * 下载 **BIRD Mini-Dev (500 题)**（及完整 Train/Dev 备选）与 **MBPP+ (EvalPlus)** / **KodCode**。
2. **双轨 Step-0 真实体检**：
   * 模型：`Qwen3-4B-Instruct-2507`（`temperature = 1.0`）。
   * 抽样：**`N = 80 题 × G = 4 = 320 条轨迹`**（严禁 `G = 1`！样本量给足，压缩 Wilson CI 宽度）。
   * 每轨分别测 4 档：`H0`（裸跑）、`H_pre`（通用规则提示）、`H_post_weak`（仅原生报错回显）、`H_post_strong`（PV-SQL 三层规则拦截器 / 公开单测+Linter 门禁）。
   * **必须落盘并汇报的 7 个指标（按单题有效混合组统计）**：
     1. 整体通过率 $R$；
     2. 有效混合组占比（$0 < \bar R_G(x) < 1$ 的题目比例，须 $\ge 35\%$）；
     3. 拦截触发率 $q_{\text{err}}$（须 $\ge 15\%$）；
     4. $p_{\text{rescue}}$ 与 $p_{\text{clean}}$（附 95% Wilson CI）；
     5. 差值 $p_{\text{rescue}} - p_{\text{clean}}$（期望 $\ge +10\text{pp}$）；
     6. $\bar m_{\text{err}}^+$、$\bar m_{\text{err}}^-$ 与实测聚合信用 $C_{\text{hijack}}$（期望 `H_post_weak` 为负、`H_post_strong` 为正！）；
     7. Step-0 推理期强弱关系：$R(H_{\text{post}}^{\text{strong}}) > R(H_{\text{pre}}) \ge R(H_0)$。

> ### 🚩 强制汇报节点 M0（Phase 0 结束）
>
> **Agent 必须在此暂停，将 BIRD-SQL 与 MBPP+ 的 Step-0 真实体检表发给用户与外部强模型审阅！**
>
> * **Go 条件**：至少有一条真实轨道的 `H_post_strong` 满足 $C_{\text{hijack}} > 0$（$p_{\text{rescue}} > p_{\text{clean}}$）、有效混合组 $\ge 35\%$、$q_{\text{err}} \ge 15\%$。
> * **No-Go / 止损条件**：若两条真实轨道在 `H_post_strong` 下均出现 $C_{\text{hijack}} \le 0$，**立刻停机讨论**（切勿私自强行开训或退回自造合成题）。

### Phase 1 详细步骤（Day 3–6，单卡 H100 80GB，约 30–40 GPU·h）

在 M0 胜出的真实主基准上，用高配 GRPO（`prompts_per_step=16, G=8, 120–150 步, 全参数或 LoRA r=32, kl_coef=0.0` 主跑并附 `0.01` 对照）跑齐以下 **8 个对比臂**（每臂在 H100 上约 3.5–5 小时）：

1. `Bare GRPO`（$H_0$）
2. `Proactive GRPO`（$H_{\text{pre}}$）
3. `Reactive GRPO (Weak)`（$H_{\text{post}}^{\text{weak}}$，验证左区 TACA 现象）
4. `Reactive GRPO (Strong)`（$H_{\text{post}}^{\text{strong}}$，验证右区功劳劫持：带壳涨、FAIR 反升、脱壳裸分跌）
5. `Reactive + Filter`（丢弃含拦截的轨迹 —— 平凡基线）
6. `Reactive + CLEANER (SAAR)`（参考 `Open-CLEANER` 实现，回滚删错步）
7. `Reactive + RGA-Zero (Turn Loss-Mask)`（整个被拦截 turn 置 $A'=0$，严格中性）
8. `Reactive + RGA-Mask`（整个被拦截 turn 置 $A'=\min(A, 0)$，温和负偏置） \*(注：RGA 必须对\*\*整个被拦截 turn（思考 + 动作）\**施加门控，并在 Phase 1 末补 1 组 `action-only` 消融直接回应 CLEANER Appendix C。)*

* **四大核心评测指标（每 20 步在全量独立测试集上用 A6000/L20 测一次）**：
  1. **FAIR ($\downarrow$)**：首次尝试触发拦截的比例；
  2. **$R_{\text{bare}}$ ($\uparrow$)**：拆掉脚手架后的裸模型通过率；
  3. **$R_{\text{scaff}}$ ($\uparrow$)**：保留脚手架时的带壳通过率；
  4. **ERR ($\uparrow$)**：测试时人为注入一次报错/拦截后的单步自救成功率（一刀切开 RGA 与 CLEANER-SAAR）。

> ### 🚩 强制汇报节点 M1（Phase 1 结束）
>
> **Agent 必须暂停汇报**：8 臂完整训练曲线（$R_{\text{bare}}, R_{\text{scaff}}, \text{FAIR}, \text{ERR}$）、实测 $C_{\text{hijack}}$ 随步数演化、RGA vs CLEANER-SAAR 的二维帕累托对比（零样本裸分 vs 报错自救率）、以及 `kl=0` vs `kl=0.01` 和 `full-turn` vs `action-only` 消融。确认主结论扎实后再进 Phase 2。

### Phase 2 详细步骤（Day 7–10，单卡 H100 80GB，约 20–28 GPU·h）

1. **第二真实基准验证**：在 M0 的另一条真实轨道（BIRD-SQL 或 KodCode/MBPP+，或 BFCL v3 + AgentSpec）上跑核心 5 臂（`Proactive`、`Reactive Strong`、`Filter`、`CLEANER-SAAR`、`RGA`），验证跨领域泛化。
2. **补齐 `Fission-GRPO` 风格基线**与 **AppWorld 4B 左区锚点（0 GPU 复用已有实测 $p_{\text{rescue}}=1.2\% \ll \bar R_G$）**，形成完整的真实世界双相图。

> ### 🚩 强制汇报节点 M2（Phase 2 结束）
>
> 汇报双真实基准主表、与 Fission-GRPO / TACA / CLEANER 的完整对比，确认是否进入 Phase 3 收尾。

### Phase 3 详细步骤（Day 11–14，单卡 H100 80GB，约 25–35 GPU·h）

1. **跨规模与跨家族完整 RL 验证**：在单卡 H100 上用 `Qwen3-8B` 和 `Mistral-7B-Instruct-v0.3` 跑主真实基准的核心 4 臂（`Proactive`、`Reactive Strong`、`CLEANER-SAAR`、`RGA`），彻底证明结论跨规模、跨模型族成立。
2. **3-Seed 统计收尾**：在 Phase 1 主基准核心 4 臂上补齐 **3 个随机种子**，报 `mean ± SD`、配对 McNemar / 聚类 bootstrap 95% CI。

> ### 🚩 强制汇报节点 M3（Phase 3 结束，论文定稿前最终审计）
>
> 汇总全套跨模型 × 跨真实基准主表与 Figure 1–5，进入论文正文撰写。

---

## 4. 每次汇报的强制格式与红灯熔断线

### 4.1 汇报模板（M0–M3 必填）

```markdown
## 汇报节点 [M0/M1/M2/M3] 进展报告
- **累计算力**：XX GPU·h（A6000/L20: XX h；H100: XX h）
- **基准与样本口径**：[数据集名称, N 题 × G 次, 有效混合组占比]
- **核心结果表**：[各臂 R_scaff, R_bare, FAIR, ERR, q_err, p_rescue, p_clean, C_hijack, 95% CI / p值]
- **异常与红灯审计**：是否触发以下任一红灯？
- **下一步建议**：[继续 / 调参 / 止损]
```

### 4.2 红灯熔断线（触发任一条必须立刻停机汇报）

1. **🔴 红灯 1（未进入劫持区）**：Step-0 体检中 `H_post_strong` 的 $C_{\text{hijack}} \le 0$ 或 $p_{\text{rescue}} \le p_{\text{clean}}$。
2. **🔴 红灯 2（梯度枯竭）**：有效混合组占比 $< 25\%$ 或拦截触发率 $q_{\text{err}} < 10\%$。
3. **🔴 红灯 3（训练崩溃）**：输出乱码/复读、平均轮数塌陷至 $\approx 1$、或 `rollout-train` logprob Pearson $r < 0.95$。
4. **🔴 红灯 4（核心现象未出现）**：Phase 1 `Reactive GRPO (Strong)` 跑完 120 步后 FAIR 持续下降且 $R_{\text{bare}}$ 持平或高于 `Proactive GRPO`。