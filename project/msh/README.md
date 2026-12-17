# MSH 项目代码（P0 链路）

对应方案：[MSH_CoEvolution_Research_Proposal.md](../../document/MSH_CoEvolution_Research_Proposal.md)；计划：[plan_P0.md](../../document/plan_P0.md)。

## 环境（SCU 大数据计算中心，2026-12-14）

- **CPU/AppWorld/SFT 环境**：`MSH/envs/msh`（Python 3.11.18；appworld 0.1.3.post1、pydantic 1.10.27、torch 2.6.0+cpu、transformers 5.22.1、peft 0.21.2、accelerate 1.15.0）。
- **vLLM 环境**：`MSH/envs/vllm`（Python 3.11.18；vLLM 0.10.2、torch 2.8.0+cu128、transformers 5.27.1、peft 0.22.0、accelerate 1.16.0）。只用于本地 Qwen3-4B 推理/训练，避免与 AppWorld 的 pydantic 1.10 冲突。
- AppWorld：数据 0.1.0，`APPWORLD_ROOT=MSH/dataset/appworld`、`APPWORLD_CACHE=MSH/envs/cache/appworld`；`msh/config.py` 会按项目位置自动推出。
- 续写子进程默认使用当前解释器（`sys.executable`），可用 `MSH_PYTHON` 覆盖。
- 凭据：本目录 `.env`（权限 600，已 gitignore），包含 `ARK_API_KEY`、`ARK_BASE_URL`、`TEACHER_MODEL` 等。
- 外网：当前机器直连；运行时设置 `MSH_PROXY=""`，不要使用旧百度代理。
- 版本、数据 hash、划分：`manifests/environment_manifest.json`、`manifests/splits_manifest.json`。
- **所有实验经 Slurm 提交**，不在登录节点运行；`normal_test` 队列 30 分钟自动杀任务。缓存、临时文件、环境都在项目目录内。

## 模块

| 文件 | 内容 | 对应 |
|---|---|---|
| `msh/agent.py` | H_0：ReAct 代码 agent（官方 prompt）+ 前缀重放 | T2、T3 |
| `msh/trace.py` | 轨迹 schema | T2 |
| `msh/agent.py` | H_0：ReAct 代码 agent（官方 prompt）+ 前缀重放；支持部署 harness 后缀 | T2、T3 |
| `msh/trace.py` | 轨迹 schema | T2 |
| `msh/students.py` | 学生后端：`api`（旧 DeepSeek，调试用）/ `vllm`（本地 Qwen3-4B） | G0 |
| `msh/llm.py` | 教师客户端（deepseek-v4.1-flash，thinking 开启）与用量记账 | — |
| `msh/counterfactual.py`、`msh/worker.py` | 反事实续写（每次续写是带硬超时的子进程），估计 $\hat Q$ | T4 |
| `msh/ladder.py` | 教学 harness：定位器、帮助阶梯 L0–L4 的 prompt | T5、T6 |
| `msh/infopolicy.py` | 信息白名单、参考解访问控制、泄漏审计 | T6 |
| `msh/kappa.py` | 修复距离估计量；HF `ActionScorer` 与 vLLM `VLLMScorer` | T7 / G0 |
| `msh/repair.py` | 单步与迭代 MSH 流程；支持固定档位 baseline | T5–T8 |
| `msh/splice.py` | 拼接轨迹复验、导出 SFT 数据 | T8 |
| `msh/profile.py` | 帮助画像：Rep/Cov、档位、外化收益、组件、保留率、历史 | T9 |
| `msh/harness.py` | 部署 harness 组件（prompt rule / hook / observation / structural） | 贡献 3 |
| `scripts/rollout.py` | 批量采样 | T2 |
| `scripts/repair_demo.py` | 端到端演练；`--iterative`、`--fixed-level` | T10 |
| `scripts/export_sft.py`、`scripts/train_sft.py` | 成功轨迹导出 SFT、LoRA-SFT | G1 |
| `scripts/evaluate.py` | TGC/SGC、按场景 bootstrap、交互项 | 评测 |
| `scripts/smoke_vllm.slurm`、`scripts/g1_rollout.slurm`、`scripts/g1_sft.slurm` | GPU smoke/warm-start 作业 | G0/G1 |

## 运行

```bash
cd /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh
export APPWORLD_ROOT=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/dataset/appworld
export APPWORLD_CACHE=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/envs/cache/appworld
export MSH_PROXY=""
PY=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/envs/msh/bin/python

# CPU tests (submit through Slurm on this cluster)
srun -p normal_test -N1 -n1 -c8 --time=00:15:00 $PY -m pytest -q -p no:warnings tests/

# GPU smoke / warm-start / one rollout (see scripts/*.slurm)
sbatch -p gpu-A6000 --export=ALL,MSH_VLLM_DTYPE=bfloat16,VLLM_ATTENTION_BACKEND=FLASH_ATTN scripts/smoke_vllm.slurm
SFT_LIMIT=4 SFT_MAX_STEPS=4 sbatch -p gpu-A6000 scripts/g1_sft.slurm
sbatch -p gpu-A6000 --export=ALL,MSH_VLLM_DTYPE=bfloat16,VLLM_ATTENTION_BACKEND=FLASH_ATTN scripts/g1_rollout.slurm
```

`MSH_STUDENT=api|vllm` 切换学生；`MSH_VLLM_BASE_URL`、`MSH_VLLM_MODEL_NAME`、`MSH_VLLM_MODEL`、`MSH_VLLM_MAX_MODEL_LEN` 控制本地服务。`msh/students.py` 与 `msh/kappa.py` 的 vLLM 适配器必须使用同一个模型和温度。

**V100 特殊配置**（vLLM 的 bf16 检查要求 compute capability >= 8.0；V100 用 fp16）：
```bash
sbatch -p gpu_v100 -c 3 --time=00:30:00 \
  --export=ALL,MSH_VLLM_DTYPE=float16,VLLM_ATTENTION_BACKEND=XFORMERS,\
MSH_VLLM_GPU_UTIL=0.70,MSH_VLLM_MAX_MODEL_LEN=32768,MSH_VLLM_CHUNKED_PREFILL=0 \
  scripts/smoke_vllm.slurm
```
A6000/L20 用 `MSH_VLLM_DTYPE=bfloat16`、`VLLM_ATTENTION_BACKEND=FLASH_ATTN`、`GPU_UTIL=0.90`、`MAX_MODEL_LEN=40960`。

## 当前限制

- 学生/打分器一致性、SFT、评测、画像/分流/三方系统仍在逐步实现；详细状态见 `document/progress.md` 与 `document/implementation_plan.md`。
- 旧的 API 学生（deepseek-v4-flash）只用于调试，不能用于研究结论。
- 修复距离必须在完整上下文上计算，不能截断。
- AppWorld 的数据与解包代码（`.bundle` 内容）只留在本机，不得公开。
