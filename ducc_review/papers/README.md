# 参考论文与开源代码清单

> **用途**：集群侧 arXiv 访问不便，这里同步了 Phase B 主线最相关的 10 篇论文原文。
> **维护**：本目录由外置大脑（Claude）推送，集群只读。**新增论文请另开目录，不要改这里。**
> **核验状态**：arXiv ID 与 GitHub 地址均从 PDF 原文提取（2026-12-28），不是凭记忆写的。

---

## 1. 论文清单

| 文件 | arXiv | 标题（缩写） | 在我们主线里的角色 |
|---|---|---|---|
| `TACA.pdf` | `2611.11330v1`（2026-11-08） | *When Credit Turns Against Tools: Transition-Aware Credit Assignment in Agentic RL* | **直接基线**。TACA 的 Advantage Projection 是 Bi-RGA 步骤 2 的单边版 |
| `FEEs.pdf` | `2609.08404v1`（2026-09-08） | *Environments as Scaffold: Enriching Feedback to Bootstrap Self-Evolving Agents* | **动机来源**。§5.4 / Fig.6 证明组内反馈异质性导致训练震荡 |
| `fission-grpo.pdf` | `2601.15625` | Fission-GRPO | 相关方法（额外裂变重采样，2× 开销） |
| `inscribe.pdf` | `2612.30546` | InScribe | 相关方法（清洁/提示分队列，2× 开销） |
| `cleaner.pdf` | `2601.15141` | Open-CLEANER | **已 clone** `third_party/Open-CLEANER`；`RollbackManager` 的 `rollback_probability` 是随机化触发的现成实现 |
| `From Rebound to Remedy.pdf` | `2604.01476v3`（**COLM 2026**） | *Understanding and Mitigating Reward Hacking via Representation Engineering* | **机制类比 + 实验技术**（correct-reward cap）。⚠️ 它讲的是 reward hacking，**不是**脚手架依赖 |
| `RAGEN.pdf` | `2504.20073` | RAGEN | 多轮 agent RL 的训练框架参考 |
| `CATCH.pdf` | `2609.39533` | CATCH | 相关工作 |
| `autoscaffold.pdf` | `2611.14515` | AutoScaffold | 脚手架自进化相关工作 |
| `ASH.pdf` | `2611.23124` | ASH | 脚手架相关工作 |

---

## 2. 开源代码（**请集群 clone 到 `third_party/`**）

`third_party/` 已在 `.gitignore` 中，clone 进去**不会**被提交。

| 论文 | 仓库 | 优先级 | 用途 |
|---|---|---|---|
| **TACA** | `https://github.com/tmlr-group/TACA` | **高** | 直接基线的官方实现，核对 Advantage Projection 的确切形式 |
| **FEEs** | `https://github.com/HongbangYuan/EnvAsScaffold` | **高** | 组内反馈一致性开关的实现方式 |
| **CATCH** | `https://github.com/THUAIS-Lab/CATCH` | 中 | 相关方法 |
| **RAGEN** | `https://github.com/RAGEN-AI/RAGEN` | 中 | 多轮 agent RL 框架 |
| **PATS** | `https://github.com/shi-yipeng/PATS` | 低 | 参考 |
| **Lego-RL** | `https://github.com/LegoX/Lego-RL` | 低 | 参考 |
| **Open-CLEANER** | 已在 `third_party/Open-CLEANER` | — | 已 clone |
| **TACA（verl 分支）** | `https://github.com/langfengQ/verl-agent` | 中 | FEEs 论文引用的 verl-agent 变体 |
| **verl 主仓** | `https://github.com/volcengine/verl` | **高** | RAGEN / Open-CLEANER 都基于它；我们的 GRPO 实现应对齐 |

**以下论文的 PDF 里没有找到 GitHub 链接**，若需要请从论文正文脚注或作者主页找，**不要猜**：
`fission-grpo`、`inscribe`、`cleaner`（论文正文未给）、`From Rebound to Remedy`、`autoscaffold`、`ASH`。

---

## 3. clone 命令

```bash
cd /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
mkdir -p third_party && cd third_party
git clone https://github.com/tmlr-group/TACA.git
git clone https://github.com/HongbangYuan/EnvAsScaffold.git
git clone https://github.com/volcengine/verl.git
git clone https://github.com/RAGEN-AI/RAGEN.git
git clone https://github.com/THUAIS-Lab/CATCH.git
```

**⚠️ 若 GitHub 直连失败**，沿用已恢复的 SSH RemoteForward 代理（见 `tools/proxy/proxy_on.sh`），
**不要**改用镜像站（镜像站的仓库可能是旧的或被改过）。

**clone 后请回报**：每个仓库的 `git log -1 --format=%H %ci`（commit hash 与日期），
这样论文里引用的实现版本可追溯。

---

## 4. 第二批（2026-12-30 追加，6 篇）

| 文件 | arXiv | 标题（缩写） | 在我们主线里的角色 |
|---|---|---|---|
| **`GCA.pdf`** | `2610.23148v1`（2026-10-16） | *Grounded Credit Assignment in RL for Multi-Turn Search Agents* | **⚠️ 最接近的先验工作，必须在论文里精确区分。** 它用**可验证子结果**（证据检索 / 答案正确）修正 group-relative advantage。**与 Bi-RGA 步骤 1 结构相近但对象不同**（GCA 按任务子结果切分信用；Bi-RGA 按"是否收到增强反馈"分层基线 + 按轮角色投影） |
| **`TIR.pdf`** | `2605.06326v1`（2026-05-07） | *Teaching Thinking Models to Reason with Tools: A Full-Pipeline Recipe for Tool-Integrated Reasoning* | **Plan C1 候选。** 关键发现：**"naively enabling a Python tool does not induce interleaved thinking"**——Qwen3-4B-Thinking 工具调用次数仅 **0.07**、30B 为 **0.00**。**与我们遇到的问题同类：给了工具但不调用。** 论文无 GitHub 链接 |
| `critique-grpo.pdf` | `2506.03106v7`（2026-06-06） | *Advancing LLM Reasoning with Natural Language and Numerical Feedback* | 相关工作（自然语言 + 数值反馈） |
| `r3l.pdf` | `2601.03715v2`（2026-05-22） | *R3L: Reflect-then-Retry RL with Language-Guided Exploration, Pivotal Credit, and Positive Amplification* | 相关工作。代码 `github.com/shiweijiezero/R3L` |
| `MulFeRL.pdf` | `2601.22900v2`（2026-05-30） | *MulFeRL: Enhancing RL with Verbal Feedback in a Multi-turn Loop* | 相关工作（多轮口头反馈） |
| `help-is-not-always-a-cost.pdf` | `2612.01473v1`（2026-12-01） | *Help Is Not Always a Cost: Difficulty-Aware RL for Efficient Hybrid Intelligence* | 相关工作（难度感知、是否求助） |

### ⚠️ 关于 "TIR-Math" 这个名字

外部裁定里说的 "TIR-Math（MATH-500 + AMC + AIME24/25 + OlympiadBench，1000+ 题）"，
**其实是 TACA 的评测套件**（`TACA.pdf` §Evaluation setup：MATH500 / AIME 2024 / AIME 2025 / AMC 2023 / OlympiadBench / GSM8K），
**不是 `TIR.pdf` 的评测集**（TIR 用的是 AIME25 / HMMT25 / IMOAnswerBench / BeyondAIME）。

**⇒ Plan C1 的实质是"用 TACA 的 Python 沙箱数学设定"，而非"用 TIR 这篇论文"。命名容易混淆，报告里请写全。**
