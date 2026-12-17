# MSH 实施计划与实验决策（v1，2026-12-14）

> 用途：把“开启全量实验前”的设计选择、代码改造顺序、验收 Gate 和资源纪律固定下来，后续所有实现与实验以此为准。方案理论部分仍以 `MSH_CoEvolution_Research_Proposal.md` 为准；本文件只记录工程与实验决策。

## 0. 当前状态

- 当前最终版方法文档已定稿；P0 单步链路在旧机器上跑通。
- 2026-12-14 已在 SCU 大数据计算中心重建项目内 CPU 环境：`MSH/envs/msh`（Python 3.11.18、AppWorld 0.1.3.post1、torch 2.6.0+cpu、transformers 5.22.1）。项目 17 项测试、`appworld verify tests`、`verify tasks` 均通过。
- 当前代码是 P0 原型：采样学生是 API 模型，打分器是本地 Qwen3（可截断），SFT 训练、评测、画像/分流/三方系统、baseline 均未实现。详见 `progress.md` §0.0 与 2026-12-14 日志。
- 2026-12-14 更新：vLLM 学生、`VLLMScorer`、LoRA-SFT、批量 rollout/eval、修复 demo 已实现；warm-start 数据已扩到 221 条教师成功轨迹（82 个 train 任务，3 次采样）。当前在 L20 训练 4B/12k/3ep（`runs/sft/warmstart_4b_clean_3ep_12k`），完成后用 10 场景×1 题做 dev 决策评测（`EVAL_N=10 EVAL_PER_SCENARIO=1`），避免此前“前 3 题同属一个场景”的偏置。
- CPU 端到端修复 smoke 已通过（API 学生、`--scorer none`、fixed L0）：`22cc237_2` 的 `k*=9` 修复后拼接轨迹 verifier 重放成功、无帮助残留。定位器在 `82e2fac_3` 上找到 `step 8 wrong_library_source`。剩余待验：LoRA 学生 + vLLM scorer 的真实 GPU 修复。
- 2026-12-15 更新：**G1 通过**（完整 dev_sel 30：`tgc=0.500`、`tgc_loaded=0.536`、`sgc=0.300`）；**G2 通过**（1961643，4B 3ep + vLLM scorer，`287e338_1` 的 `k*=11` 被 L0 修复，$\hat\kappa=0$，verifier 重放成功）。P1 已提交 1961697：对 train 前 5 个失败做 $m=n=1$ 描述性修复统计。两个 32k 上下文超限题（`0d8a4ee_2`、`4fab96f_1`）由 1961683 在 40960 下补跑。

## 1. 已锁定决策

### 1.1 Benchmark

| 项 | 决策 |
|---|---|
| 主 benchmark | **AppWorld 0.1.0**，锁定仓库 SHA `42b5bcf3cd334fee33f0c37c02070a9f5807add5` |
| 数据口径 | train 90 题 / 30 场景；dev 57 / 19，拆 dev_val 9 场景、dev_sel 10 场景；test_normal 168 / 56；test_challenge 417 / 139 |
| 使用规则 | train 只用于诊断与训练数据；dev_val 只给教学 harness（`S_val`，参考解开放）；dev_sel 用于模型/部署 harness 接受检验与 checkpoint 选择（参考解关闭）；test_normal / test_challenge 只在方法锁定后报告一次 |
| 第二 benchmark | **暂缓**。等 AppWorld 上 P1–P4 验证有效后，再评估 τ²-bench；Terminal-Bench 2.0 / SWE-bench 只作可选外部效度 |

### 1.2 Baseline

分三档。P2/P3/P4 的“必须”项没做完，不进入下一阶段。

**P2（RQ1，帮助量与选择信号）必须：**

1. 固定档位 $L_0$–$L_4$（同一定位器、同一拼接管线）；
2. 拒绝采样 SFT（只用 $L_0$）；
3. 完整专家模仿（负对照）；
4. PSP-SFT（任务级特权指令，保留指令训练）；
5. Harness-Zero 式 PASS/REPLACE SFT；
6. CausalFlow-L4（反事实定位 + 词面最小替换 + 拼接 SFT）；
7. AHEAD-hint（LLM 定位 + 单档纠正提示 + 学生重采样 + 拼接）；
8. 选择信号代理至少 3 个：HiLL $\rho$、AHEAD $\delta$、随机；预算允许时加 SkillScaffold $U_{\rm grp}$、trainable rate / $u(p)$、$L_4$ 惊讶度。

**P3（RQ2，分流）必须：**

1. 全部内化；
2. 全部外化；
3. COVE 式 LLM 路由；
4. Model or Harness? 式 fault-side 路由；
5. 随机路由；
6. 本文 $\bar{\kappa}_c$ + 可部署性。

**P4（RQ3，系统）必须：**

1. 只训练模型（拒绝采样 SFT，harness 冻结）；
2. 只进化 harness（GEPA 式，模型冻结）；
3. Self-HPO 式交替（难题集驱动、只追加机制）；
4. 本文三方系统。

**可选/后续：** WHALE、HarnessAdapt-RL、CoTrace、HAD、LEAP。外部方法统一用 Qwen3-4B + SFT + 同一 AppWorld 预算复现**核心机制**，论文中明确写“core-mechanism reproduction”，不声称逐行复现。

**公平对比规则：** 同一学生初始 checkpoint、同一 train 任务、同一环境步数预算、同一教师 token 预算、同一 SFT token 预算、同一评测 split；每个实验臂至少 3 个训练种子；报告 $J(\theta,H)$、$J(\theta,H_0)$、交互项 $I_t$ 与成本。

### 1.3 教师

| 项 | 决策 |
|---|---|
| 推理环境 | vLLM 0.10.2 + torch 2.8.0+cu128 + transformers 4.57.6 + tokenizers 0.22.2。**A6000/L20 用 bf16 + V1 FlashAttention；V100 跑 fp16 + XFORMERS/V0 时生成只有 ~0.3–0.4 token/s，不能用于 AppWorld rollout，V100 只用于训练。** |
| 模型 | DeepSeek-V4.1-Flash（火山方舟 `ep-20261029211152-2mbnj`），thinking 开启 |
| reasoning effort | 默认 `low`。定位器质量关键，先用 `low`；$L_2$/$L_3$ 帮助生成可在测量后改用 `minimal`（若质量不降、token 明显减少） |
| 采样参数 | 定位器 `max_tokens=24000`；帮助生成 `max_tokens=12000`；温度按 API 默认，不做随机性调参 |
| 网络 | 计算节点直连；运行脚本设置 `MSH_PROXY=""`，不使用旧百度代理 |

实现上给 `ChatModel.chat` 增加可选的 `reasoning_effort` 参数，定位器用默认 `low`，帮助生成可按配置覆盖；所有调用记录 token 与耗时。

### 1.4 超参数与搜索设置

| 参数 | 初始值 | 说明 |
|---|---|---|
| 轨迹最大步数 | 40 | 方案讨论过 30→40；步数耗尽型失败单独统计 |
| 修复后续写预算 | $\max(40, k+16)$ | 修复步之后至少再给 16 步 |
| 候选步数 $K$ | 3 | 定位器输出，从早到晚验证 |
| 每档采样数 $m$ | 4 | 方案工程建议 |
| 每次续写数 $n$ | 4 | 方案工程建议 |
| 修复阈值 $\beta$ | 0.5 | 先固定，P1 做 $\{0.25,0.5,0.75\}$ 敏感性 |
| 最多迭代修复步数 $M_{\rm fix}$ | 3 | 单步不可修复时启用 |
| $\kappa_{\max}$ | 待 P1 校准 | 先记录分布，不硬编码；候选方案：分位数或 P2 校准 |
| 教学 harness 评测集 $\mathcal S_{\rm val}$ | 20–30 条 dev_val 失败轨迹 | 每轮重建 |
| 训练种子 | 3 | 正式结论至少 3 个 |

### 1.5 Warm-start

- **第一版数据**：`project/msh/runs/rollout_train_r0/` 中 70 条 train 成功轨迹（API 学生 deepseek-v4-flash，H0 下采样）。只使用 `success=True` 且 `task_id` 属于 train 的轨迹。
- **当前数据**：三次采样合并为 221 条成功轨迹（82 个唯一 train 任务），`data/sft/warmstart_train_combined3_plan.jsonl`；`train_sft.py` 用头尾截断保留成功收尾（4B/12k 保留头 4096 + 尾 8192）。
- **目标**：Qwen3-4B LoRA-SFT 后在 dev_sel 上 TGC 达到 15–30%（test 只在最后报告一次）。若 dev_sel 达不到 15%，依次尝试：
  1. 用教师 DeepSeek 在 train 上生成更多成功轨迹；
  2. 使用 `code/metaevo-ai_harness-zero/envs/appworld/` 的 SFT 管线生成审查数据；
  3. 换 Qwen3-8B（若显存允许）。
- **禁止**：使用 dev_sel / test 的任何轨迹或参考解训练。

### 1.6 评测与统计

- 主指标：AppWorld TGC / SGC；每轮报告 $J(\theta,H)$、$J(\theta,H_0)$、$I_t$。
- 汇总脚本按 split 输出 TGC/SGC、交互项、帮助画像曲线、组件数与上下文长度、行为保留率、单步可修复率、泄漏率。
- 统计：按场景配对 bootstrap；先估噪声，再按 80% 功效决定样本量；checkpoint 只在 dev_sel 选。
- 数据口径：`reference_solution()` 只对 **train / dev_val** 开放；dev_sel 参考解关闭。因此 G2/P1 的修复实验必须用 **train 或 dev_val 失败轨迹**，不能用 dev_sel 失败轨迹。`dev_val` 仅用于教学 harness 的 $\mathcal S_{\rm val}$，dev_sel 只做模型/部署 harness 验收。
- 子集评测：早期为省算力用 10 场景 × 1 题时，报告 `tgc_loaded` 与 `sgc_evaluated`（只统计实际跑过的场景），不要把子集 `sgc`（完整 split 口径）当结论；最终报告用完整 dev_sel 30 题。
- 成本四轴：$C_{\rm env}$、$C_{\rm teacher}$、$C_{\rm score}$、$C_{\rm train}$；所有 baseline 在 $C_{\rm env}+C_{\rm teacher}$ 上对齐。

## 2. 实施阶段与验收 Gate

| 阶段 | 内容 | 验收 |
|---|---|---|
| **G0 学生/打分器一致** | vLLM 服务 Qwen3-4B；采样与打分同模型、同温度、完整上下文；`VLLMScorer` 与 HF `ActionScorer` 在短上下文一致 | 单元测试通过；1 条 train 轨迹 smoke 成功 |
| **G1 Warm-start** | 导出 70 条成功轨迹为 SFT 数据；LoRA-SFT Qwen3-4B；dev_sel 评测 | dev_sel TGC 15–30%；否则按 §1.5 换数据/模型 |
| **G2 单步修复** | 用 Qwen3-4B 跑 10–20 个 train 失败状态：定位 → 验证 → 阶梯 → $\kappa$ → 拼接 → 复验 | 单步可修复率 ≥30%；否则启用迭代修复并重测 |
| **G3 Baseline smoke** | 固定档位 + Harness-Zero + PSP-SFT 各跑 10–20 题 | 实现正确、预算可比、无泄漏 |
| **G4 P1 描述研究** | 档位分布、$\hat{\kappa}$ 形状、簇分布、可部署性、评测噪声 | 生成 P1 报告；确定 $\kappa_{\max}$、$m,n$、$\beta$、`max_steps` |
| **P2 RQ1** | 固定档位 vs MSH vs 外部帮助方法 | 最小可发表集完成 |
| **P3 RQ2** | 分流规则对比 | 可学性+可部署性优于全部内化/外化 |
| **P4 RQ3** | 三方系统 vs 交替协同进化基线 | 联合性能与 $J(\theta,H_0)$ 同步提升 |

## 3. 代码改造清单

| 文件/新增 | 内容 |
|---|---|
| `msh/config.py` | 增加学生/打分器配置、vLLM base URL、模型路径、温度、`max_model_len` |
| `msh/students.py` | 新增 `vllm_student(temperature)`，接口同 `api_student`；保留 API 学生为 fallback |
| `msh/kappa.py` | 新增 `VLLMScorer.logprob(messages, action)`，用 `/v1/completions` + token id + `prompt_logprobs`；保留 HF `ActionScorer` 做一致性测试 |
| `msh/worker.py`、`scripts/rollout.py`、`scripts/repair_demo.py` | 统一通过 `MSH_STUDENT=api|vllm` 选择学生 |
| `msh/repair.py` | 增加迭代修复 `repair_iterative`；记录每步 $\hat{\kappa}$ 与总成本 |
| `msh/profile.py` | 补 `Rep/Cov` 分开、外化收益、关联组件、行为保留率、历史曲线、簇目录 |
| `msh/routing.py`（新增） | D1–D4 可部署性、分流规则、置信区间 |
| `msh/harness.py`（新增） | 部署 harness 组件（prompt 规则、检查 hook、观测格式化）、剪枝/重试/预算转移 |
| `msh/teaching.py`（新增） | 教学 harness 版本、诊断材料、GEPA 式提议与接受 |
| `msh/baselines.py`（新增） | 固定档位、PSP-SFT、Harness-Zero 式、CausalFlow-L4、AHEAD-hint、选择信号代理 |
| `scripts/export_sft.py`（新增） | 从轨迹生成 SFT JSONL，含 loss mask 与 $\bar{\kappa}$ 权重 |
| `scripts/train_sft.py`（新增） | Qwen3-4B LoRA-SFT，支持 resume、dev_sel checkpoint 选择 |
| `scripts/evaluate.py`（新增） | TGC/SGC 汇总、配对 bootstrap、$J(\theta,H_0)$、$I_t$、成本 |
| `scripts/serve_vllm.sh`（新增） | Slurm 作业内启动 vLLM，单卡、32k 上下文、`--dtype float16`（V100）或 `bfloat16`（A6000） |
| `tests/` | 新增 `test_vllm_scorer.py`、`test_sft_export.py`、`test_repair_iterative.py`、`test_profile.py`、`test_routing.py` |

## 4. 运行与资源纪律

- 只用 `srun` / `sbatch`，不在登录节点跑实验；快速验证用 `normal_test`（30 分钟自动杀）。
- 每次 GPU 作业默认 **1 张卡、最短时间**；先 smoke（1 条轨迹 / 1 步训练 / 短上下文），再放大。
- 作业内只启动一个 vLLM 服务，所有子进程走 `localhost`；避免每个子进程重复加载模型。
- 作业结束 `scancel`；日志、缓存、临时文件都在项目目录内。
- 大规模实验前先给用户报告：目的、资源量、预计时长、验收标准。

## 5. 风险与待优化点

| 风险 | 应对 |
|---|---|
| vLLM 的 GPU 兼容性 | vLLM 的 bf16 检查要求 compute capability >= 8.0；V100（7.0）显式用 `--dtype float16` + `XFORMERS` 仍可用。优先 A6000/L20 的 bf16；V100 作为可用的低成本回退。 |
| vLLM 与 transformers 版本冲突 | vLLM 0.10.2 必须搭配 transformers 4.x；当前固定 `transformers==4.57.6`、`tokenizers==0.22.2`，并卸载了不兼容的 `kernels` 包。不要在 vLLM 环境再跑会升级 transformers 的 pip install；装 peft/accelerate 后要复核并重新固定。 |
| Qwen3-4B 显存 | A6000 48GB，`max_model_len=40960`、`--enforce-eager`，先 smoke 再放大 |
| 教师延迟高（约 150s/次） | 缓存定位/帮助结果；帮助生成可降 `minimal`；批量调用 |
| 70 条 warm-start 数据不足 | 按 §1.5 生成教师轨迹或换 Harness-Zero 数据 |
| 单步可修复率低 | G2 启用迭代修复；P1 重新评估 |
| 加权 SFT | 已实现 token 级权重（`to_sft_record` → `SFTDataset.weights` → `WeightedTrainer`）；P1 的 per-token $\hat\kappa$ 为 0–1.24，$T_w=1.0$ 时权重 0.29–0.47，旧默认 0.05 会把 L4 压到 $10^{-15}$。1961952 在 A6000 完成 1 step（`train_loss=1.7023`，adapter 已保存），GPU 路径验证通过。 |
| Baseline 复现成本高 | 先做核心机制；选择信号代理复用同一批候选日志，避免重复 rollout |
| 评测噪声大 | 先估噪声；dev_sel 配对 bootstrap；test 只报告一次 |

## 6. 决策记录

| 日期 | 决策 | 理由 |
|---|---|---|
| 2026-12-14 | 主 benchmark 锁定 AppWorld；第二 benchmark 暂缓 | 用户决定；先验证方法有效性 |
| 2026-12-14 | baseline 先做核心机制，后续再贴近原文 | 用户决定；控制成本、保证公平 |
| 2026-12-14 | 教师继续 DeepSeek-V4.1-Flash，默认 effort=low | 用户决定；定位质量优先，帮助生成可按测量调整 |
| 2026-12-14 | 第一版 warm-start 用 70 条 train 成功轨迹 | 已有数据、零额外采样成本；不足时再生成 |
| 2026-12-14 | 初始 $m=n=4$、$\beta=0.5$、`max_steps=40` | 方案工程建议；P1 校准 |
| 2026-12-14 | SFT 截断改为 **head+tail**，上下文 12288；不再用 `ids[:L]` 头部截断 | 221 条成功轨迹中位 10,259 token、77% 超过 8192；头部截断会切掉末尾 `complete_task`，模型学不会收尾。head 保留至多 4096 token 的 system+任务指令，剩余预算保留尾部 |
| 2026-12-14 | 4B-Instruct 优先于 8B base 做 warm-start | 8B base + 1 epoch 在 dev_sel 3 题为 0/3，且出现“伪造完成”；4B-Instruct 1 epoch 已在 train 上 1/3，成本更低、指令跟随更好 |
