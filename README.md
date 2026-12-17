# MSH：模型–部署 Harness–教学 Harness 协同进化

> 快照时间：2026-12-17  
> 仓库用途：把当前开发机上的 MSH 项目以**代码、文档、配置和小型审计结果**的形式同步到 GitHub，供另一台开发机上的模型审阅实现、定位 bug、提出训练/实验建议。  
> 本仓库**不含**模型权重、数据集、Python 环境、运行轨迹、adapter 和任何凭据。

## 1. 项目概况

MSH 研究的问题是：

> 一个 agent 的能力缺口，应该由模型学会（内化），还是由部署期 harness 补上（外化）？两者如何与教学 harness 一起协同进化？

核心对象：

- 学生模型 $\theta$：当前主线为 Qwen3-4B-Instruct-2507，本地 vLLM 推理与 LoRA-SFT。
- 部署 harness $H$：起点 $H_0$ 是 AppWorld 官方 simplified ReAct code agent prompt；$H$ 由有 trigger/scope/provenance/acceptance 的组件组成，不能是全局无条件 prompt。
- 教学 harness $\mathcal G$：定位器 + 帮助阶梯 L0–L4 + 信息白名单 + 搜索参数；目标是提高修复覆盖率 `Cov`，同时降低修复距离 `κ`，并保持 `Leak=0`。
- 帮助阶梯：L0 无帮助重采样；L1 告知失败；L2 约束提示；L3 机制提示（可读参考解）；L4 教师动作。
- 修复距离：$\kappa_\ell=\mathrm{KL}(\pi^{\mathrm{acc}}_\ell\Vert\pi_\theta)$，按 token 归一化；分解为依赖度与稀有度。
- 主评测：联合性能 $J(\theta,H)$，每轮同时报告 $J(\theta,H_0)$ 和 2×2 交互项 $I_t$。

方法理论以：

```text
document/MSH_CoEvolution_Research_Proposal.md
```

为准；早期版本在 `document/archive_method_docs/`，只作历史。

## 2. 开发环境与算力

### 2.1 集群

当前开发在东南大学大数据计算中心登录节点 `login01` 上完成；**所有 GPU 作业通过 Slurm 提交，不在登录节点直接跑 GPU**。

常见分区：

| 分区 | GPU | 用途 |
|---|---|---|
| `gpu-A6000` | RTX A6000 48GB | 主要 SFT/评测 |
| `gpuB` | 8×GPU 节点，当前见到 H100 80GB | 较快/较长作业 |
| `gpu_v100` | V100 32GB | 兼容性测试；bf16 不可用，需 fp16 |
| `normal_test` | 测试队列 | 30 分钟自动杀任务，只做 smoke |

当前约束：

- 登录节点没有 `nvidia-smi`；
- `normal_test` 有 30 分钟强杀限制；
- GPU 按量计费，先 smoke 再放大；
- 不把大文件、模型、数据写入 git。

### 2.2 Python/运行环境

| 环境 | 用途 | 关键版本 |
|---|---|---|
| `envs/msh` | A 线 AppWorld 0.1.3 + CPU/SFT | Python 3.11；appworld 0.1.3.post1；pydantic 1.10；torch 2.6.0+cpu；transformers 5.22.1；peft 0.21.2 |
| `envs/vllm` | 本地 Qwen 推理/训练 | Python 3.11；vLLM 0.10.2；torch 2.8.0+cu128；transformers 5.27.1 |
| `extension/appworld-dev/env` | B 线 AppWorld 0.2.0.dev0 | pydantic 2.12.5；fastapi 0.121.3；starlette 0.50.0 |

A 线和 B 线**完全隔离**：A 线用于 0.1.3 正式实验；B 线用于 0.2.0 数据/任务生成与迁移验证。不要把两边的 adapter、轨迹或分数混用。

### 2.3 AppWorld 版本

| 线 | package | data | root |
|---|---|---|---|
| A 线 | AppWorld 0.1.3.post1 | data 0.1.0 | `dataset/appworld` |
| B 线 | AppWorld 0.2.0.dev0，commit `42b5bcf` | data 0.2.0 | `extension/appworld-dev/root` |

`base_dbs`、API 文档、官方 0.2.0 参考数据在本地，不进入本仓库。

### 2.4 模型与教师

- 学生：`Qwen3-4B-Instruct-2507`，本地 vLLM；base 模型，非 warm-start 时是 $\theta_0$。
- 备选强模型：`Qwen3-8B`（本地已下载，未进入本仓库）。
- 教师：DeepSeek-V4.1-Flash（火山方舟），thinking enabled，reasoning effort low；凭据只在本地 `.env`。

A 线 adapter、B 线 adapter、warm-start 数据均在本地；**旧 0.1.3 adapter 不能直接用于 0.2.0**。

## 3. 仓库内容

```text
README.md
.gitignore
project/msh/
  msh/                 # H0 agent、trace、学生、教师、κ、repair、splice、harness
  scripts/             # rollout / eval / SFT / round / calibration 脚本
  tests/               # 单元/集成测试
  prompts/             # 官方 ReAct prompt
  manifests/           # split、环境清单
  README.md            # 工程接口与运行命令
document/
  MSH_CoEvolution_Research_Proposal.md
  progress.md
  experiment_results.md
  appworld_ext.md
  appworld_ext_calibration.md
  appworld_b_line_pilot.md
  experiment_protocol.md
  full_framework_design.md
  implementation_plan.md
  GPT-advice/
  reading_notes/
  figures/
extension/appworld-dev/
  README.md
  configs/
  manifests/
  scripts/
  repo/generate/tasks/task_generators/msh_dev_*.py
```

未上传：`model/`、`dataset/`、`envs/`、`project/msh/runs/`、`project/msh/data/`、`extension/appworld-dev/root*/`、`extension/appworld-dev/env/`、完整上游 repo、`paper/` PDF、平台 PDF、`.env`、`.ssh/`。

## 4. 当前实验结果

### 4.1 A 线：AppWorld 0.1.3

已有结果只作阶段性证据，不能当作方法已稳定有效：

| 实验 | 结果 |
|---|---|
| θ0 基线 | 三 seed 47/90 = 0.522 |
| v3 | 三 seed 49/90 = 0.544 |
| v5 | 三 seed 42/90 = 0.467 |
| lr5e5 | 三 seed 54/90 = 0.600 |
| lr5e5 − v3 | +5.6 pp，95% CI [-10.0, +20.0] |
| lr5e5 − θ0 | +7.8 pp，95% CI [-7.8, +24.4] |
| lr5e5 − v5 | +13.3 pp，95% CI [-0.0, +28.9] |

lr5e5 的 30 题 replay 2×2：

```text
theta0/H0 = 11/30, TGC 0.3667
theta1/H0 = 16/30, TGC 0.5333
```

但样本量、场景相关性和评测 seed 都会放大不确定性；**当前不能说 MSH 已经稳定优于 baseline**。

### 4.2 完整闭环 pilot

已跑通：

```text
diagnose → 路由/外化 → 模型更新 → dev_val → 教学 G → 2×2 评测
```

pilot 结果：

- 6 个 train 状态，3 个 failure；
- H externalization = 0（no-op）；
- 1 条内化修复，`train_loss=0.4567`；
- dev_val 5/9，TGC 0.444；
- G 的候选 proposal 全部被拒绝，G version 0；
- 2×2：theta0/H0 = 5/10，theta1/H0 = 6/10（+1）。

这证明链路可执行，不证明方法有效。

### 4.3 B 线：AppWorld 0.2.0 扩展数据

当前扩展池：

| 项 | 数量 |
|---|---:|
| 模板族 | 30 |
| 任务 | 180 |
| easy | 6 族 / 36 条 |
| medium | 16 族 / 96 条 |
| hard | 8 族 / 48 条 |
| train / dev / eval | 14 / 15 / 1 族，84 / 90 / 6 条 |

质量审计：

```text
validation_passed: 180/180
split audit: errors=[]
generator audit: errors=[]
semantic/difficulty audit: errors=[]
reference solution audit: 180/180 errors=[]
diversity audit: instruction_unique=167/180; initial_state=180/180; errors=[]
instance no-op: 180/180 rejected
```

主要新增能力包括：Todoist 任务/日期/标签/评论维护、跨项目逾期、文件系统归档/CSV 变换/内容去重/恢复、手机闹钟/联系人、Splitwise 结算/退款/支出更正/去重、Spotify 播放列表合并与歌手清理、Venmo 条件支付请求。

详细设计、每个族题面、verifier、负例和 split 见：

```text
document/appworld_ext.md
document/appworld_b_line_pilot.md
```

审计清单：

```text
extension/appworld-dev/manifests/b2_task_manifest.json
extension/appworld-dev/manifests/b2_split_manifest.json
extension/appworld-dev/manifests/family_metadata.json
extension/appworld-dev/manifests/custom_generator_audit.json
extension/appworld-dev/manifests/semantic_family_audit.json
extension/appworld-dev/manifests/reference_solution_audit.json
extension/appworld-dev/manifests/b2_diversity_audit.json
extension/appworld-dev/manifests/b2_instance_audit.json
extension/appworld-dev/manifests/b2_snapshot.json
extension/appworld-dev/manifests/b2_exposure_ledger.json
```

### 4.4 小规模学生/教师校准

180 条版本上 30 族各取 1 条：

- Qwen3-4B：12/30 = 40.0%；easy 3/6、medium 6/16、hard 3/8；
- 教师：30/30 = 100%；7b 首次失败为末尾换行误拒，修复后重跑成功；
- hard 与 medium 同为 37.5%，1 条/族无法区分难度层；
- 结果波动明显，只作可解性/质量 smoke，不能作为 MSH 有效性结论。

详见 `document/appworld_ext_calibration.md`。

## 5. 当前已知问题和下一步

1. A 线 lr5e5 仍是 candidate，不是确认有效；置信区间跨零。
2. 正式晋升必须使用 dev_sel 上的配对场景 bootstrap CI 下界 > 0；训练成功不等于接受。
3. 旧 0.1.3 adapter、轨迹和 F0 不能直接迁到 0.2.0；0.2.0 要重新 warm-start。
4. B 线 30 族是扩展池，不是最终 benchmark；`eval` 族也不是最终 unseen test。
5. 30 族 final 尚未冻结；final 必须来自池外新族，且先通过参考解、verifier、负例、替代解和语义 split 审计。
6. 官方 0.2.0 `test_normal` / `test_challenge` 继续冻结，不参与训练、诊断或调参。
7. 远端审阅时优先检查：
   - `project/msh/msh/repair.py`：单步/迭代修复、κ 选择；
   - `project/msh/msh/splice.py`：拼接与复验；
   - `project/msh/msh/harness.py`：组件结构/可部署性；
   - `project/msh/scripts/round_*.py`：轮级接受逻辑；
   - `extension/appworld-dev/repo/generate/tasks/task_generators/msh_dev_*.py`：扩展任务生成器；
   - `extension/appworld-dev/scripts/negative_verifier_*.py`：负例和替代解检查。

## 6. 复现说明

本仓库是**内容/进展快照**，不是完整可运行镜像。复现需要：

- 按 `project/msh/manifests/environment_manifest.json` 重建 Python 环境；
- 按 `dataset/appworld` 的 data 0.1.0 准备 A 线；
- 按 B 线 `extension/appworld-dev/README.md` 准备 AppWorld 0.2.0.dev0、base DB 和 API docs；
- 本地下载 Qwen3-4B-Instruct-2507；
- 配置教师凭据和 Slurm 路径；
- 重新生成 0.2.0 warm-start、adapter 和轨迹，不能复用 0.1.3 产物。

## 7. 安全与数据边界

- `.env`、SSH key、模型权重、数据集、运行轨迹、adapter 均不上传；
- 仓库不含 AppWorld 受保护 bundle 内容；
- 仓库不含官方 test 的任务/分数；
- 远端模型只能基于本快照做代码审阅、bug 定位、实验设计建议，不能把此快照当作完整可运行环境。
