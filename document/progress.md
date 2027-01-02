# RSI 项目进展（progress.md）

> 本文件记录项目必须遵守的规则、开发机环境和进展。进展日志按时间倒序，最新的在最上面。
>
> **新服务器上的 agent：先完整读 §M（迁移注意事项），再读 §0 规则和 §2 状态。** §1 描述的是旧开发机，不是你所在的机器。

## M. 迁移注意事项（2026-11-16 整理，新服务器上的 agent 必读）

> 读者是新 GPU 服务器上、没有旧对话记忆的 agent。读完本节应当知道：项目在做什么、为什么迁移、做到了哪一步、没带过来的资源去哪里拿、怎样还原环境、下一步做什么、内网怎么联网、用户有哪些固定要求。本节之后的 §0–§3 是旧机器上的原始记录，保留不动，只在必要处补注。

### M.1 为什么迁移

- 旧开发机 `cjy.bcc-szzj.baidu.com`：4 核 CPU、15G 内存、**没有 GPU**，CentOS 7.5，glibc 2.17。
- P0 链路已在旧机器上搭通，剩下的工作有两件只能在 GPU 上做：
  1. **修复距离 $\kappa$ 的打分。** 需要学生模型在 1–4 万 token 的 AppWorld 上下文上做 teacher-forcing 前向，求修复动作的对数概率。CPU 上即使只保留动作位置的 logits，注意力计算也会 OOM（§2.3）。
  2. **真正的学生模型。** 研究用的学生是本地 Qwen3-4B-Instruct-2507，需要 vLLM 推理服务、SFT warm-start 和多轮 LoRA-SFT。P0 只能用 API 模型 deepseek-v4-flash 临时充当学生，它在 train 上 TGC 77.8%，失败分布与 Qwen3-4B 完全不同，**P0 的统计数字不能用于研究结论**。
- 用户决定（2026-11-06）：旧机器停止跑实验，后续工作全部在 GPU 服务器上进行。

### M.2 项目背景

- **用户**：百度健康的 agent 策略工程师实习生。业务侧的团队项目是"基于 Agentic Loop 的百看内容自进化策略架构"，相关代码和文档在旧机器的 `~/research`、`~/baidu/health/med_new_search`，**与本项目无关，不迁移**。
- **本项目 `rsi`**（recursive self-improvement）是用户的独立科研项目，目标是一篇关于"模型–harness 协同进化"的论文。算力和 API token 由公司提供，API 用量不设上限。
- **方案演进**（文件都在 `document/`）：
  1. v0.1 LAHE：用户的原始 idea（VALU 梯度对齐 + LOHI + F2S 事后转换）。文献调研后发现各组件都有先例，F2S 有三处反证，见 `idea_assessment.md`、`reference_paper.md`。
  2. v0.2 MSH：主信号改为修复距离 $\kappa$，帮助只作用在经反事实验证的决定性步上。
  3. v0.3：扩展为模型、部署 harness、教学 harness 三方协同进化，主指标为联合性能 $J(\theta,H)$。
  4. **当前最终版（唯一继续修改的方法文档）**：`MSH_CoEvolution_Research_Proposal.md`。把已有工作的好思想融入同一个回路（§3.1 思想来源表），§12 是按用户提问写的疑问解释，其中发现的问题已并入正文（§12.7 清单）。v0.1、v0.2、v0.3 只作历史，不再修改。
- **文献**：`paper/` 下 46 篇 PDF，分 A–H 八类，索引 `paper/README.md`，全文文本 `paper/_txt/`；逐篇笔记 `document/reading_notes/g1–g9`。最接近的工作：PSP、Harness-Zero、Self-HPO、COVE、CausalFlow、AHEAD、HAD、LEAP、HiLL、SkillScaffold、HarnessAdapt-RL、CoTrace、GEPA。

### M.3 核心思想速读（细节以当前最终版方法文档为准）

- **主问题**：一个能力缺口，该由模型学会（训练进权重），还是由 harness 补上（做成部署期组件）？标题 *Learn It or Scaffold It?*
- **三个对象**：
  - 学生模型 $\theta$：计划用 Qwen3-4B-Instruct-2507，先 SFT warm-start；备选 Qwen3-8B。
  - 部署 harness $H$：起点 $H_0$ 是 AppWorld 官方的 simplified ReAct code agent（官方 prompt），我们在 `msh/agent.py` 重新实现。
  - 教学 harness $\mathcal G$：定位器 + 帮助阶梯 + 泄漏过滤 + 搜索参数，教师是 deepseek-v4.1-flash。
- **贡献 1：最小充分帮助 MSH（方案 §4）。**
  1. 对一条失败轨迹，教师给出候选决定性步 $k$ 和替换动作；"重放前缀 → 替换这一步 → 学生无帮助续写 → 环境判定"，成功率 $\hat Q\ge\beta$ 才认定 $k^\star$。
  2. 在 $k^\star$ 上沿帮助阶梯搜索：$L_0$ 让学生重采样，$L_1$ 只告诉"这一步会失败"，$L_2$ 约束提示，$L_3$ 机制提示（可读参考解），$L_4$ 教师直接给动作。
  3. 修复距离 $\kappa_\ell=\mathrm{KL}(\pi^{\rm acc}_\ell\Vert\pi_\theta)$，等于依赖度加稀有度（式 (1)），也等于学生自身难度 $\log(1/p_\theta)$ 加帮助造成的扭曲（式 (1b)）。所以 $L_0$ 在预算内能修好就用 $L_0$；否则在能修好的档里选 $\hat\kappa$ 最小的。
  4. 拼接：学生前缀 + 修复动作（删去帮助文本）+ 学生无帮助续写，环境复验成功后作为 SFT 数据，按 $\bar\kappa$ 加权。
- **贡献 2：内化还是外化（方案 §5）。** 按失败簇统计可修复率 $\mathrm{Rep}_c$、可内化覆盖率 $\mathrm{Cov}_c$、平均修复距离 $\bar\kappa_c$、档位分布、可部署性 $\mathrm{Dep}_c$、外化收益 $\hat G^{\rm ext}_c$。$\bar\kappa_c\le\kappa_{\max}$ 时内化（训练进模型）；否则若可部署且外化收益的置信区间大于 0，就外化（做成 harness 组件）；都不满足则暂缓。可部署性判定保留 D1–D4 四个候选，在实验中比较。
- **贡献 3：三方协同进化（方案 §6）。** 三方共享帮助画像 $\Phi$，有六条促进关系。模型学会某簇后，部署 harness 剪掉对应组件、重试曾被拒的组件、把搜索预算转向未解决的簇。教学 harness 在 $\mathcal S_{\rm val}$ 上按字典序进化：先比 $\mathrm{Cov}$，再比 $\bar\kappa$，$\mathrm{Leak}=0$ 是硬约束。每轮顺序：诊断 → 分流 → 更新模型 → 更新部署 harness → 更新教学 harness → 报告 → 停止判断（§6.6）。
- **主指标**：联合性能 $J(\theta,H)$，即 AppWorld 留出集上的 TGC / SGC。每轮必报 $J(\theta,H_0)$ 和 2×2 交叉评测的交互项 $I_t$。
- **已定的用户决定**：
  - 教师 deepseek-v4.1-flash，thinking 开启，reasoning effort = low（实测这个参数几乎不影响推理长度）。
  - 学生用机器能跑的模型；API 用量不限；同意下载所需模型和数据。
  - 参考解对 train 与 dev_val 开放（方案 A），dev_sel 与测试集关闭，由 `msh/infopolicy.py` 强制。
  - 数据按场景切分：train 90 题 / 30 场景；dev 57 / 19，拆为 dev_val（9 场景，只给教学 harness）和 dev_sel（10 场景，接受检验与选 checkpoint）；test_normal 168 / 56、test_challenge 417 / 139 只在方法锁定后报告一次。种子 20261106，见 `project/msh/manifests/splits_manifest.json`。
  - 写方案不做过度防御：与已有工作有重叠很正常，重点是把好思想串成逻辑清晰的整体，加入我们的新理解。

### M.4 进度（截至 2026-11-16）

| 部分 | 状态 |
|---|---|
| 方案 | 当前最终版定稿，约 1130 行；§12 已并入正文，公式格式检查通过 |
| P0 计划 `plan_P0.md` | T0–T6、T9、T11 完成；T7（$\kappa$）、T8（拼接）代码与单元测试完成，但没在真实修复上跑过；T10 端到端演练未完成。详表见 §2.2，调试中得到的事实见 §2.3 |
| 代码 `project/msh/` | 17 项测试在旧机器上全部通过（2026-11-16） |
| 已有运行结果 | `runs/rollout_train_r0/`：train 90 题的 API 学生轨迹（91 个文件，含 20 条失败）；`runs/repair_debug*`：单条轨迹 22cc237_2 的修复调试，$L_0$ 修好后在 $\kappa$ 打分处 OOM；`runs/smoke`：冒烟测试。换学生后这些只能用于调试 |

2026-11-16 为迁移做的小改动：
- `msh/counterfactual.py`：续写子进程原来写死旧机器的 python 路径，改为当前解释器 `sys.executable`，可用环境变量 `MSH_PYTHON` 覆盖。
- `msh/config.py`：教师与 API 学生的代理原来写死，改为默认 `http://agent.baidu.com:8891`、可用 shell 环境变量 `MSH_PROXY` 覆盖（`MSH_PROXY=""` 表示直连；在 import 时读取，写进 `.env` 无效）。
- `manifests/environment_manifest.json`：补齐参考仓库的 URL 与 SHA、模型的 HF 仓库名；新增 `manifests/requirements_p0_cpu.txt`（旧机器 venv 的 pip freeze，CPU 版 torch，只作参考）。
- 项目内所有路径都由 `msh/config.py` 按代码位置推出（`RSI_ROOT = project/msh/../..`），没有写死的绝对路径。`README.md`、`environment_manifest.json` 和 `dataset/`、`model/` 下的下载脚本里出现的 `/home/work/...` 是旧机器路径，新机器上照实际路径替换。

### M.5 迁移包内容与未迁移的资源

**迁移包**：旧机器 `/home/work/rsi-backup`，目录结构和命名与 `rsi` 完全相同。放到新服务器后改名回 `rsi`。旧机器上 `rsi/dataset`、`rsi/model` 是指向外部存储的软链接，迁移包里是普通目录，只放了下载脚本。

| 目录 | 迁移包里有 | 没放进来（在新机器上获取） |
|---|---|---|
| `code/` | 空目录 | 3 个参考仓库（共 182M），见下表 |
| `dataset/` | `appworld/.tmp/dl.sh`、`pdl.sh` 两个下载脚本及日志 | AppWorld 数据 0.1.0（解包后 194M）；`appworld/experiments/outputs/`（`appworld verify` 的产物，15M，可再生） |
| `document/` | 全部 | — |
| `model/` | `logs/dl_models.sh` 下载脚本及日志 | Qwen3-0.6B（1.5G）、Qwen3-1.7B（3.8G）、Qwen3-4B-Instruct-2507（7.6G） |
| `paper/` | 全部：46 篇 PDF、`_txt/`、`README.md`（共 89M） | — |
| `project/` | `msh/` 的代码、prompts、tests、manifests、runs、`.env`、`.gitignore`、`README.md` | `__pycache__`、`.pytest_cache`；venv（1.4G，不能跨机器复用，需重建） |

`project/msh/.env`（权限 600）里有火山方舟的 API key，已随包带上。迁移包要走安全渠道传输，不要放进 git 仓库或公共位置。

**旧机器上的原始位置**（如果能直接从旧机器拷贝，比重新下载快）：

| 资源 | 旧机器路径 |
|---|---|
| 参考代码 | `/home/work/rsi/code/<仓库目录>` |
| AppWorld 数据 | `/home/work/cloud/rsi/dataset/appworld/data`（`rsi/dataset` 指向 `/home/work/cloud/rsi/dataset`） |
| 模型权重 | `/home/work/cloud/rsi/model/<模型名>`（`rsi/model` 指向 `/home/work/cloud/rsi/model`） |
| venv | `/home/work/cloud/envs/msh`，基于 `~/miniforge3/envs/research` 的 Python 3.11.18 |
| HF 缓存 | `/home/work/cloud/hf_cache`（几乎是空的，不用拷） |

**重新获取的来源与版本**：

| 资源 | 还原到 | 来源 | 版本锁定 |
|---|---|---|---|
| AppWorld 代码仓库 | `code/StonyBrookNLP_appworld` | https://github.com/StonyBrookNLP/appworld | `42b5bcf3cd334fee33f0c37c02070a9f5807add5`（2026-09-03） |
| Harness-Zero | `code/metaevo-ai_harness-zero` | https://github.com/metaevo-ai/harness-zero | `8697d54462e45caaa239b0a999acacd36399435b`（2026-10-26） |
| AppWorld leaderboard（官方 agent 轨迹） | `code/StonyBrookNLP_appworld-leaderboard` | https://github.com/StonyBrookNLP/appworld-leaderboard | `e903f4aa1c0d34856219a042cb7990b556410373`（2026-11-04） |
| AppWorld Python 包 | venv | PyPI `appworld==0.1.3.post1` | 与 manifest 一致 |
| AppWorld 数据 | `dataset/appworld/data` | https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle（34280074 字节） | 数据 0.1.0；`data/tasks` 的 sha256 见 `environment_manifest.json` |
| Qwen3-4B-Instruct-2507（主学生） | `model/Qwen3-4B-Instruct-2507` | HF `Qwen/Qwen3-4B-Instruct-2507`（也可用 hf-mirror.com 或 ModelScope） | 下载时的最新版 |
| Qwen3-1.7B、Qwen3-0.6B（调试用小模型） | `model/Qwen3-1.7B`、`model/Qwen3-0.6B` | HF `Qwen/Qwen3-1.7B`、`Qwen/Qwen3-0.6B` | 同上 |

参考代码只读，不在里面开发。AppWorld 仓库里的 `.bundle` 文件由 git-lfs 管理，旧机器 git 1.8.3 没有 lfs，所以环境用 pip 包安装，仓库 clone 只用于阅读 `experiments/` 代码。

注意：manifest 里的 `tasks_sha256` 实际是 `data/datasets/` 目录（划分文件）的哈希，字段名不准确。算法：对目录下所有文件按相对路径排序，依次把"相对路径字符串 + 文件字节"喂进同一个 sha256。还原后用同样算法核对，值应为 `036deb39…024a04`。

### M.6 新服务器还原步骤

下面的命令以工作目录 `/home/work/rsi`、代理 `agent.baidu.com:8891` 为例，按新机器实际情况替换。每做完一步在 §3 记日志。

1. **摸排新机器**，结果写进本文件（新增"新机器基本情况"一节，§1 改标为"旧开发机"）：
   - GPU：`nvidia-smi`（卡型、显存、数量）、CUDA 驱动版本；
   - CPU、内存、磁盘（`df -h`，确认哪块是大容量数据盘）；
   - `ldd --version`（glibc）、python、git 版本；
   - 网络：按 M.8 的表逐项 `curl -I -m 15` 测直连和代理。
2. **放置迁移包**：解压并改名为 `rsi`。若有独立数据盘，像旧机器一样把 `rsi/dataset`、`rsi/model` 换成指向数据盘的软链接，先把包里的下载脚本挪过去。
3. **Python 环境**（Python 3.11，venv 或 conda 都可，建议放数据盘）：
   - `pip install appworld==0.1.3.post1`，再装与 GPU 驱动匹配的 CUDA 版 torch、`vllm`、`transformers`、`peft`、`accelerate`、`openai`、`httpx`、`pytest`。其余依赖参照 `project/msh/manifests/requirements_p0_cpu.txt`，不要原样安装其中的 `torch==2.6.0+cpu`。
   - 注意 vLLM 会锁定特定的 torch 与 transformers 版本，以 vLLM 的要求为准，装完后跑一遍测试确认 transformers 版本变化没影响 `msh/kappa.py`。
   - `appworld install`（解包 AppWorld 的应用代码到 site-packages）。
   - glibc 低于 2.28 时，`libcst`、`greenlet` 编译会失败，加 `--only-binary=libcst,greenlet`。
4. **AppWorld 数据**：
   - 先试官方命令 `APPWORLD_ROOT=<rsi>/dataset/appworld appworld download data`。
   - 太慢时（旧机器单连接约 4KB/s）用 `dataset/appworld/.tmp/pdl.sh` 的 24 路分段下载，脚本里的路径和代理按新机器修改。拼好后改名为 `data-0.1.0.bundle`，用下面的 Python 解包：

```python
import os
from appworld.common.constants import PASSWORD, SALT
from appworld.common.path_store import path_store
from appworld.common.utils import unpack_bundle
os.makedirs(path_store.data, exist_ok=True)   # 运行前 export APPWORLD_ROOT=<rsi>/dataset/appworld
unpack_bundle(bundle_file_path="<rsi>/dataset/appworld/.tmp/data-0.1.0.bundle",
              base_directory=path_store.root, password=PASSWORD, salt=SALT)
```

   - 校验：`ls data` 应有 `api_docs base_dbs datasets tasks version.txt`；`version.txt` 为 0.1.0；按 M.5 的算法核对哈希；`appworld verify tests`（旧机器 138 项通过）与 `appworld verify tasks`（147/147 通过）。
5. **模型**：参照 `model/logs/dl_models.sh`，设置 `HF_HOME` 到数据盘，`hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir <rsi>/model/Qwen3-4B-Instruct-2507 --exclude "*.gguf"`，小模型同理。HF 慢时可设 `HF_ENDPOINT=https://hf-mirror.com`。
6. **参考代码**：在 `code/` 下 `git clone <url> <目录名>`，再 `git checkout <SHA>`（目录名与 SHA 见 M.5）。
7. **凭据**：
   - 确认 `project/msh/.env` 权限为 600。需要的键：`ARK_API_KEY`、`ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3`、`TEACHER_MODEL=ep-20261029211152-2mbnj`、`TEACHER_THINKING=enabled`、`TEACHER_REASONING_EFFORT=low`。若 `.env` 没带过来，向用户要 key，不要猜。
   - GitHub token 不在迁移包里。需要调 GitHub API 时，请用户在新机器上建 `~/.secrets_env`（600，内容 `export GITHUB_TOKEN=...` 与 `export GH_TOKEN=...`），并在 `~/.zshrc` 末尾 `source`。
8. **验证**：
   - `cd <rsi>/project/msh && APPWORLD_ROOT=<rsi>/dataset/appworld PYTHONWARNINGS=ignore python -m pytest -q -p no:warnings tests/`，数据和模型都到位后应 17 项通过。只解压迁移包、还没下数据和模型时是 5 项通过、12 项跳过（2026-11-16 在旧机器上对迁移包实测），这是正常的。
   - 跑一题冒烟：`python -m scripts.rollout --split train --n 1 --workers 1 --out runs/smoke_newhost`，确认教师、API 学生和代理都通。
   - 更新 `environment_manifest.json` 中的 platform、python、torch（CUDA 版）、vllm 版本。

### M.7 下一步怎么做

还原并验证通过后，按顺序做下面的事。§2.4 是同一份清单的旧机器版本。开始每一步之前向用户简要汇报，大的设计选择先问用户。

1. **换成本地学生（Qwen3-4B-Instruct-2507，vLLM 服务）。**
   - 现状：学生在三处被调用，都写死为 API 学生 `msh.students.api_student`：`msh/worker.py`（反事实续写的子进程）、`scripts/rollout.py`（批量采样）、`scripts/repair_demo.py`（带帮助的采样，`temperature=1.0`）。
   - 做法：在 `msh/students.py` 增加 vLLM 学生，接口与 `api_student(temperature)` 相同，返回 `(policy, meter)`；vLLM 用 OpenAI 兼容接口，`stop=["\nOutput:"]`，再加一个选择学生的参数或环境变量，三处统一切换。
   - AppWorld 上下文 1–4 万 token，`max_model_len` 至少设到 32768，并确认模型支持这个长度。
2. **$\kappa$ 打分改用 vLLM 的 prompt logprobs。**
   - 现状：`msh/kappa.py` 的 `ActionScorer.logprob(messages, action)` 返回动作 token 的对数概率之和与 token 数，用 transformers 在 CPU 上做 teacher-forcing。`Repairer._kappa` 对每个被接受的动作分别算"带帮助"和"不带帮助"两次。
   - 做法：实现同接口的 vLLM 打分器，把"chat 模板渲染后的上下文 + 动作"作为 prompt，设 `prompt_logprobs` 取动作位置的 logprob。打分模型必须与采样的学生是同一个模型、同一个温度（采样用温度 1，打分也按温度 1）。
   - 保留 `tests/test_kappa.py`、`tests/test_scorer.py` 的等式检查：新打分器的结果要与 transformers 前向在短上下文上一致。
3. **SFT warm-start**：让 Qwen3-4B 在 AppWorld 上的 TGC 达到 15–30%（未训练时 test-normal 约 5.4，见 PSP Table 1）。用 LoRA（peft）。数据来源**待用户决定**：教师轨迹、Harness-Zero 式审查数据、leaderboard 中官方 agent 的轨迹，见方案 §10。只能用 train 的数据。
4. **补齐 `msh/profile.py`**：可修复率 $\mathrm{Rep}_c$ 与可内化覆盖率 $\mathrm{Cov}_c$ 分开记，外化收益、关联组件、行为保留率、跨轮历史，以及跨轮簇目录（方案 §5.1、§6.2、§12.1–12.2）。
5. **完成 T10 端到端演练**：用 warm-start 后的学生在 train 上采样，取 10–20 个失败状态跑完整链路（定位 → 反事实验证 → 阶梯 → $\kappa$ → 拼接 → 复验）。报告：每个状态的环境步数、学生与教师 token、耗时、档位分布、$\hat\kappa$、拼接复验通过率。单独统计"步数耗尽型失败"，并考虑把采样步数上限从 30 调到 40（`--max-steps`）。
6. **进入 P1 描述研究**（GPU 推理，不训练，方案 §7.6）：统计单步可修复率、档位分布、$\hat\kappa$ 形状、簇分布与可部署性、评测噪声。第一道 Go/No-Go：单步可修复率 $\ge30\%$，否则启用迭代修复（§4.7）重新评估。之后是 P2（RQ1，MSH 对比固定档位）、P3（RQ2，分流）、P4（RQ3，三方系统）。

**仍待用户决定的事**：GPU 规格与数量；warm-start 数据来源；教师是否换成推理更短的模型（现在定位一次约 150 秒、约 1.2 万推理 token，`max_tokens` 必须给到 24000）；采样步数上限是否调到 40；第二环境 τ²-bench 还是 SWE 类环境；$\kappa_{\max}$ 的确定方式（方案 §10）。

### M.8 内网开发注意事项（旧机器实测，新机器上逐项复测）

**代理**
- 百度内网机器默认不能直连外网。旧机器上唯一可用的外网代理是 `http://agent.baidu.com:8891`；备用代理 `gzbh-aip-paddlecloud140.gzbh:8128` 从 2026-11-02 起一直拒绝连接。新机器先用 `curl -I -m 15 -x http://agent.baidu.com:8891 https://github.com` 测试，不通就问用户该用哪个代理。
- 旧机器在 `~/.proxy_env` 定义了 `proxy_on` / `proxy_off`，由 `~/.zshrc` 末尾 `source`。新机器可以照建，建议把默认代理设为 agent.baidu.com：

```bash
_PROXY_MAIN="http://agent.baidu.com:8891"
proxy_on() {
    export http_proxy="$_PROXY_MAIN" https_proxy="$_PROXY_MAIN" HTTP_PROXY="$_PROXY_MAIN" HTTPS_PROXY="$_PROXY_MAIN"
    export no_proxy="localhost,127.0.0.1,.baidu-int.com,.baidu.com,.gzbh,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
    export NO_PROXY="$no_proxy"
}
proxy_off() { unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY; }
```

- agent 的 Bash 工具 shell 不一定加载 `~/.zshrc`，里面默认没有代理变量。命令里直接写 `curl -x http://agent.baidu.com:8891 ...`，或在同一条命令里先 `export https_proxy=...`。
- 代理访问内网 IP（10.x 等）会返回 502，内网地址必须直连。`requests` 能识别 `no_proxy` 里的 CIDR 网段，Python 标准库 `urllib` 不能；用 `urllib` 访问内网 IP 时要用 `urllib.request.build_opener(urllib.request.ProxyHandler({}))` 强制直连。
- 本项目代码不依赖环境变量代理：教师与 API 学生通过 `msh/config.py` 的 `EXTERNAL_PROXY` 显式走代理（可用 `MSH_PROXY` 覆盖）。

**各服务的可达性（旧机器，2026-11-05）**

| 目标 | 方式 | 备注 |
|---|---|---|
| 火山方舟 `ark.cn-beijing.volces.com` | 走代理 | 教师与 API 学生都在这里 |
| github.com（clone） | 走代理 | 旧机器 git 1.8.3 无 lfs |
| api.github.com | 走代理 + token | 共享出口 IP，不带 token 返回 403；带 token：core 5000/h，search 30/min，code search 10/min |
| huggingface.co、hf-mirror.com | 走代理 | 未登录有限速提示，可用 |
| modelscope.cn | 走代理 | 可达 |
| arxiv.org（PDF 与 API）、openreview.net、Google Scholar | 走代理 | 文献检索与下载 |
| pypi.org | 走代理 | 较慢 |
| pip 内网镜像 `pip.baidu-int.com` | **直连** | `pip install -i http://pip.baidu-int.com/simple/ --trusted-host pip.baidu-int.com <包>` |
| conda.anaconda.org | 被代理的安全网关（度管家）拦截 | 尽量不用 conda 装包，用 pip；旧机器的 Miniforge 只用来提供 Python 3.11 |
| AppWorld 数据（AWS S3） | 走代理 | 单连接很慢，用分段并行下载（M.6 第 4 步） |

**GitHub**
- token 只放在 `~/.secrets_env`（权限 600），变量名 `GITHUB_TOKEN`、`GH_TOKEN`，由 `~/.zshrc` source。用法 `curl -x http://agent.baidu.com:8891 -H "Authorization: Bearer $GITHUB_TOKEN" https://api.github.com/...`。
- 不要 echo、打印或提交 token，不要写进代码、文档、日志。旧机器没有 `gh` CLI，用 curl 调 API。

**agent 工具**
- WebSearch 可用；WebFetch 在旧机器上连接被拒，抓网页一律用 `curl -x <代理>`。
- 长任务用 `setsid nohup ... &` 后台运行并写日志；Bash 工具自带的后台任务会因超时被杀。

**shell 的坑（旧机器是 zsh）**
- zsh 不按空格拆分变量：`$EX` 里的多个路径会被当成一个参数，多个路径直接写在命令里。旧机器的工具 shell 中 `VAR=... && $VAR` 也不展开，命令里一律写全路径。
- `pkill -f <模式>` 会匹配到执行命令的 shell 自身，把它杀掉；杀进程用 PID。`pgrep -f` 在等待循环里也会匹配到循环自己。
- 给用户在终端粘贴的命令不要带 `${VAR}`，oh-my-zsh 粘贴时会转义；写成具体值。
- 不要在 zsh 里用 `===` 之类的串当 echo 分隔符（会被当成命令展开报错）。

**AppWorld 的坑**
- AppWorld 用 freezegun 冻结 `time.time()`，计时要用模块加载时保存的真实时钟（`msh/llm.py` 已处理）。
- 父进程加载 torch 模型后再 fork 子进程会 OOM；续写用独立子进程（`msh/worker.py`），带 8 分钟墙钟上限和 12 分钟硬超时。

### M.9 用户偏好与协作规则

- **大数据中心开发的四条硬约束见 §0.0，优先级最高**：只改项目目录内文件、GPU 按量计费先 smoke、中文与公式渲染、及时同步进展。
- **一律用中文回复。**
- 目录严格按功能存放（§0.1）；大文件（数据集、模型、环境）放数据盘；只用普通用户，不用 root。
- 每完成一项重要工作，在 §3 追加日志（倒序，最新在上），并更新 §2 的状态；用户经常要求"同步进展"后压缩上下文，所以本文件要始终能让人接着干。
- 方案文档：只改当前最终版方法文档；写作不做过度防御；我们的判断与论文结论分开写，论文结论带出处（表号或节号）；新论文先用 arXiv API 核实 ID 再下载，并更新 `paper/README.md`。
- markdown 公式：行内 `$...$`；独立公式单行 `$$...$$`，前后空行；表格里的竖线用 `\mid`、`\lVert`、`\lvert`；不用 Unicode 上下标代替公式（用户专门抱怨过渲染问题）。
- 方案中的标签：**[论文结果]**、**[理论结论（有限条件）]**、**[研究假设]**、**[工程建议]**、**[示意]**，新写的内容沿用。
- 删除、覆盖、大规模下载之外的破坏性操作，先问用户；需求有歧义或决定影响大时先问；进展要主动汇报。
- AppWorld `.bundle` 解包内容（数据、参考解、评测代码）不得公开、不得写进文档；教师与学生都不得读测试断言、`evaluation.py`、`private_data.json`、`answer.json`。

### M.10 文件地图

| 想知道 | 看哪里 |
|---|---|
| 方案全貌 | `document/MSH_CoEvolution_Research_Proposal.md`：§0 摘要；§4–§6 三个贡献；§6.6 每轮流程；§6.8 伪代码；§7 实验与分阶段计划；§10 待决问题；§12 疑问解释 |
| 方法总图 | `document/figures/msh_coevolution.svg` |
| P0 任务与验收 | `document/plan_P0.md` |
| 文献证据 | `document/reference_paper.md`（LAHE 阶段）、`document/reading_notes/g1–g9`（g8、g9 是 v0.3 之后的 11 篇）、`paper/README.md` |
| 代码结构与运行命令 | `project/msh/README.md` |
| 版本、数据哈希、划分 | `project/msh/manifests/` |
| P0 状态与调试事实 | 本文件 §2 |
| 历史决策 | 本文件 §3 日志 |

## 0. 必须遵守的规则

### 0.0 大数据中心开发硬约束（2026-12-14 用户明确，优先级最高）

1. **文件写入范围**：所有文件修改只能发生在项目目录 `/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH` 下；严禁修改该路径以外的任何文件。Python 环境、conda env、pip/HF 缓存、AppWorld 缓存、临时文件也必须放在项目目录内（建议 `MSH/envs/`、`MSH/envs/cache/`、`MSH/tmp/`）。当前 `msh/config.py` 的 `APPWORLD_CACHE` 指向 `MSH_extracted/envs/`，`msh/counterfactual.py` 使用 `/tmp`，这两处不符合本条，正式开发前必须改到项目目录内。
2. **GPU 算力纪律**：大数据中心 GPU 按使用计费，不是免费的。用多少算力申请多少算力；默认只申请 1 张 GPU、最少 CPU、最短 `--time`；快速检查用 `normal_test`（30 分钟自动杀）或 `srun --immediate`；先用 Qwen3-0.6B、短上下文、单条轨迹做 smoke，确认链路和数值无误后再放大；作业结束主动 `scancel`，不留空转 allocation；不在登录节点跑实验。
3. **语言与格式**：一律用中文回复。行内公式用 `$...$`；独立公式用单行 `$$...$$`，且前后各留一个空行；表格中的竖线用 `\mid`、`\lVert`、`\lvert`；不用 Unicode 上下标代替公式。
4. **进展同步**：每完成一项重要工作，在 §3 追加日志（倒序，最新在上）并更新 §2 状态；涉及新机器、新环境、新决策时同步更新对应章节。

> 本节优先于 §0.1–§0.5 中与旧机器路径、旧存储布局有关的约定。

### 0.1 目录与存放
工作根目录：旧机器为 `/home/work/rsi`，新服务器以实际位置为准。所有文件严格按功能存放，禁止混用。

| 目录 | 用途 |
|---|---|
| `code/` | 获取到的开源代码，作为后续编写项目代码的基础（参考用，不在此开发） |
| `dataset/` | 公开数据集，用于训练和评测 |
| `document/` | 各类文档：进展文件、项目开展文件等 |
| `paper/` | 学术论文，提供近期工作进展和理论基础 |
| `model/` | 开源模型权重 |
| `project/` | 我们自己的项目代码 |

### 0.2 存储（下面是旧机器的布局；新服务器同样要求大文件放数据盘）
- 大体积数据集和模型权重**必须**存放在外部存储（`/dev/vdb`，挂载于 `/home/work/cloud`），不得放在系统盘。
- `rsi/dataset`、`rsi/model` 是指向外部存储的软链接（实际位置 `/home/work/cloud/rsi/dataset|model`），直接往里放即可。不要删除或替换这两个软链接。
- 外部存储只用 work 用户操作，不使用 root。
- 系统盘 `/` 可用约 13G，任何大文件下载、clone、pip/conda 安装前先 `df -h` 检查空间。

### 0.3 联网（旧机器；新服务器先按 §M.8 复测）
- 外网访问需先开代理：`proxy_on main`（agent.baidu.com:8891）；用完 `proxy_off`。
- 当前 `proxy_on`（不带参数）默认用的 gzbh 备用代理不可用，见 §1.3。
- 内网 pip 镜像不需要代理：`-i http://pip.baidu-int.com/simple/ --trusted-host pip.baidu-int.com`。
- 密钥（GitHub token 等）只放在 `~/.secrets_env` 或项目 `.env`，不得写入代码、文档或日志。

### 0.4 文献与文档
- 新论文先核实 arXiv ID（arXiv API），再下载到 `paper/<类别>/`，并更新 `paper/README.md`。范围只限与当前 idea 某个具体机制直接相关的工作。
- 文献结论必须带出处（表号/节号）；我们的判断和论文结论分开写。
- 主文档：
  - **当前方案**：`document/MSH_CoEvolution_Research_Proposal.md`（v0.1 / v0.2 / v0.3 保留作历史版本，不再修改）；
  - P0 计划：`document/plan_P0.md`；
  - 文献依据：`document/reference_paper.md`（写于 LAHE 阶段，v0.3 之后新增的 11 篇见笔记 g8、g9）；
  - 早期评估：`document/idea_assessment.md`（针对 v0.1 LAHE，已过时，仅作历史参考）；
  - 逐篇笔记：`document/reading_notes/g1–g9`。
- 写方案时不做过度防御：重点是把已有好思想融入模型–harness 协同进化这个任务，加入我们的新理解，串成逻辑清晰的整体。
- markdown 公式按 v0.1 写法：行内 `$...$`，独立公式单行 `$$...$$` 且前后空行，表格中的竖线用 `\mid`、`\lVert`、`\lvert`，不用 Unicode 上下标代替公式。

### 0.5 工程
- 代码在 `project/msh/`，说明见其 `README.md`。凭据只放 `project/msh/.env`（600，已 gitignore）。
- AppWorld `.bundle` 解包内容（数据、参考解、评测代码）只留本机，不得公开、不得写进文档。
- 教师与学生都不得读取测试断言、`evaluation.py`、`private_data.json`、`answer.json`；参考解只允许 train 与 dev_val 任务使用（dev_val 只服务于教学 harness 的 $\mathcal S_{\rm val}$；dev_sel 与测试集关闭），由 `msh/infopolicy.py` 强制检查。
- 杀进程用 PID，不用 `pkill -f`（会匹配到执行命令的 shell 自身）；本工具的 shell 中 `VAR=... && $VAR` 不展开，命令里写全路径。

## 1. 旧开发机基本情况（2026-11-05 摸排，只描述旧机器；新服务器的情况另写一节）

### 1.1 系统与算力
- 主机：`cjy.bcc-szzj.baidu.com`，CentOS 7.5.1804，内核 5.10，glibc 2.17。
- CPU 4 核，内存 15G，无 swap。
- **无 GPU**：没有 `nvidia-smi`，没有 `/dev/nvidia*`，lspci 只有虚拟显卡 Cirrus Logic GD 5446。训练和本地推理大模型不可行，模型只能通过 API 调用或在别的机器上跑。
- 软件：系统 python3.6.8、git 1.8.3；Miniforge 位于 `~/miniforge3`，conda 环境 `research`（python 3.11）。

### 1.2 存储
| 设备 | 挂载点 | 容量 | 已用 | 可用 | 说明 |
|---|---|---|---|---|---|
| `/dev/vda1` | `/` | 40G | 27G | 12G（71%） | 系统盘（2026-11-06） |
| `/dev/vdb` | `/home/work/cloud` | 492G | 约 28G | 约 440G | 外部存储，属主 work；含 research 13G、模型 13G、msh 环境 1.4G、AppWorld 数据 0.2G |

- 外部存储布局：
  - `/home/work/cloud/research`：原 `~/research` 整体迁入，`~/research` 现为指向它的软链接，原路径照常使用。
  - `/home/work/cloud/rsi/dataset`、`/home/work/cloud/rsi/model`：由 `rsi/dataset`、`rsi/model` 软链接指向。
  - `lost+found` 属 root，不要动。
- 系统盘主要占用：`~/baidu` 7.4G、`~/.comate-server` 1.4G、`~/miniforge3` 1.1G。

### 1.3 网络
实测结果（curl，超时 12–25s）：

| 目标 | 直连 | agent.baidu.com:8891 | gzbh-aip-paddlecloud140.gzbh:8128 |
|---|---|---|---|
| google / scholar.google | 不通 | 200 | 拒绝连接 |
| github.com | 不通 | 200 | 拒绝连接 |
| api.github.com | 不通 | 带 token 200（core 5000/h，search 30/min）；不带 token 403 | 拒绝连接 |
| arxiv.org / arXiv API | 不通 | 200 | 拒绝连接 |
| openreview.net | 不通 | 200 | 拒绝连接 |
| pypi.org | 不通 | 200（较慢） | 拒绝连接 |
| huggingface.co（含 API）/ hf-mirror.com | 不通 | 200 | 拒绝连接 |
| modelscope.cn | 不通 | 302（可达） | 拒绝连接 |
| conda.anaconda.org | 不通 | 被安全网关拦截 | 拒绝连接 |
| pip.baidu-int.com（内网） | 200 | — | — |

- 结论：外网只能走 agent.baidu.com:8891；gzbh 代理端口拒绝连接（11-02 起持续不可用）。
- conda 包暂时装不了（唯一可用的代理拦截 conda.anaconda.org），Python 包改用 pip（内网镜像或 pypi）。
- Ducc 自带的 WebSearch 工具可用；WebFetch 工具不可用，抓网页用 curl。
- GitHub API 必须带 token（`~/.secrets_env` 中的 `GITHUB_TOKEN`），共享出口 IP 不带 token 会 403。

## 1b. 新开发机基本情况（gajl-hbd-feed001，2026-11-16 摸排）

### 1b.1 系统与算力
- 主机 `gajl-hbd-feed001.gajl.baidu.com`，CentOS 6.3，内核 5.10.0-1.0.0.44，系统 glibc 2.12。
- CPU：AMD EPYC 7502，128 线程。内存 503G，无 swap。
- **无 GPU**：没有 `nvidia-smi`、没有 `/dev/nvidia*`，lspci 只有 ASPEED 显卡。迁移的前提（vLLM、真实长度的 $\kappa$ 打分）在本机不成立，GPU 去向待用户决定。
- 全组共享，所有人都用同一个 Unix 账号 `work`。本项目只允许改 `/home/work/cjy`，不改 `~/.bashrc`，不写 `~`、`/tmp` 下的其他位置。
- 文件权限挡不住同组同事：大家是同一个 uid，`chmod 600` 对他们无效。

### 1b.2 存储
| 挂载点 | 容量 | 可用 | 说明 |
|---|---|---|---|
| `/` | 19G | 686M（97%） | 系统盘，基本满，不要往上写 |
| `/home`（含 `~/cjy`） | 7.0T | 2.4T | 项目、环境、数据、模型都放这里 |
| `/home/disk1-5`、`/ssd1-3` | — | — | 在 `~/cjy` 之外，不用 |

- 布局：`~/cjy/rsi`（项目，`dataset/`、`model/` 是普通目录，不再用软链接）；`~/cjy/envs/`（Python、venv、缓存、证书、环境脚本）。

### 1b.3 Python 环境
- 系统 glibc 2.12 太旧，跑不了新版 Python。做法：用 uv 装 cpython 3.11.14 到 `~/cjy/envs/python`，再用 patchelf 把解释器改为 `/opt/compiler/gcc-12/lib/ld-linux-x86-64.so.2`（glibc 2.33），原文件备份为 `python3.11.orig`。
- venv：`/home/work/cjy/envs/msh`。torch 2.6.0+cpu 从 download.pytorch.org 走代理装，其余按 `manifests/requirements_p0_cpu.txt` 从 pip.baidu-int.com 直连装；`pip check` 无冲突。
- uv 会擅自在 `~/.local/bin` 建软链接，用 uv 时要设 `UV_PYTHON_BIN_DIR` 到 `~/cjy` 下或加 `--no-bin`。
- 环境脚本：`source /home/work/cjy/envs/rsi_env.sh` 设置 `APPWORLD_ROOT`、`APPWORLD_CACHE`、`HF_HOME`、pip/uv 缓存和 `TMPDIR`（都在 `~/cjy/envs` 下）；需要外网时再执行 `proxy_on`。
- `appworld install` 默认把测试代码解到 `~/.appworld`，必须先设 `APPWORLD_CACHE=/home/work/cjy/envs/cache/appworld`（`rsi_env.sh` 已设）。

### 1b.4 网络（代理用 IP，CA 用新证书包）
- `agent.baidu.com` 解析出 172.31.46.19 和 10.228.14.34 两个 IP；后者访问 pypi、火山方舟、modelscope、openreview、hf-mirror 会超时。代理一律写 `http://172.31.46.19:8891`。
- 系统 CA 证书包是 2010 年的，验证不了 github、huggingface 等。改用 `~/cjy/envs/certs/cacert.pem`（certifi 2026-09），由 `proxy_env.sh` 导出 `SSL_CERT_FILE` 等变量。
- 走 172.31.46.19 的实测：github、google、scholar、arxiv（含 API）、openreview、pypi、huggingface.co、download.pytorch.org 均 200；modelscope 302；火山方舟 401（能连上）；api.github.com 不带 token 403；conda.anaconda.org 超时。直连只有 pip.baidu-int.com 可用。
- 下载大文件时的坑：
  - git 链接的是系统 libcurl + NSS，过代理连 GitHub 报 SSL connect error。参考仓库改从 codeload.github.com 下指定 SHA 的源码包（`code/logs/clone_refs.sh`），没有 `.git`，版本记在各目录的 `REVISION`。
  - AppWorld 的 S3 HTTPS 地址过代理不返回数据，HTTP 地址可以；HTTP 无加密校验，所以解包后核对哈希。
  - hf-mirror 和 ModelScope 过代理都不返回文件数据；huggingface.co 单连接约 0.1–0.4 MB/s，多路 Range 并行约 2 MB/s（`model/logs/pdl_models.py`）。

## 1c. 当前开发机基本情况（SCU 大数据计算中心 login01，2026-12-14 摸排）

> 这是项目当前实际所在的机器。§1、§1b 描述的是此前的两台旧机器，不再用于实验。

### 1c.1 系统与调度
- 主机 `login01`，Rocky Linux 8.5，Slurm 调度系统。登录节点无 GPU；平台明确要求**禁止在登录节点直接运行程序**，所有实验用 `sbatch` / `srun` 提交。
- 可用 GPU 队列（实测/`sinfo`）：
  - `gpu_v100`：8 节点 × 8 张 Tesla V100-SXM2-32GB，单节点最多 8 卡；每申请 1 卡自动配 3 个 CPU 核。当前可申请到单卡。
  - `gpu_v100_low`：3 节点，同 V100，低优先级。
  - `gpuB`：5 节点，每节点 8 卡，每卡 80GB 级（H100 级，节点名 h002–h005、h008）。
  - `miggpuB`：1 节点 16 个 MIG 3g.40gb 实例。
  - `gpu-A6000`：1 节点 × 8 张 48GB；`gpu-L20`：1 节点 × 8 张 48GB。
  - `normal_test`：CPU 验证队列（fat01），**30 分钟自动杀掉所有任务**，只用于快速检查脚本。
- 登录节点 28 核 / 251G 内存；GPU 节点内存 480–960G。GPU 驱动 580.126.20，CUDA 13.0。
- 已装模块：`anaconda3-2024.10-1`、`cuda-11.3`–`cuda-12.8`、`gcc-12.3.0` 等；系统 Python 3.12，未装 appworld。

### 1c.2 存储
- 项目位置 `/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH`（nvme；用户组免费配额 500G，share 目录 2T）。
- 当前项目约 14G：模型 13G、AppWorld 数据 136M、论文与文档约 90M、代码与轨迹少量。
- `dataset/`、`model/` 是普通目录，不再使用旧机器的软链接布局。

### 1c.3 网络
- 登录节点与计算节点（fat01 实测）**都可直连外网**：pypi、github、hf-mirror 返回 200；火山方舟返回 401（说明可达，缺鉴权）；`huggingface.co` 不通。
- 旧的百度代理 `agent.baidu.com:8891` 在本机无法解析，**不能再用**。运行项目时用 shell 环境变量 `MSH_PROXY=""` 覆盖 `msh/config.py` 的默认值（或后续把默认值改为直连）。
- conda 官方源、conda-forge、`download.pytorch.org` 均可达。

### 1c.4 资源还原
- 2026-12-14 用 7z 补齐 `MSH.zip` 的解压：`unzip` 因 “overlapped components” 拒绝，7z 正常。当前 25,093 个文件 / 14G。
- AppWorld 数据 0.1.0 已还原：`data/datasets` 的 sha256 为 `036deb39…024a04`，与 `environment_manifest.json` 一致；`version.txt` 为 0.1.0。
- 模型齐全：Qwen3-0.6B 1.5G、Qwen3-1.7B 3.8G（2 个分片）、Qwen3-4B-Instruct-2507 7.6G（3 个分片，index total_size 8,045,591,552 字节）。
- 项目代码、文档、论文、参考仓库均已完整还原。`runs/rollout_train_r0/` 的 90 条 API 学生轨迹：70 成功 / 20 失败（TGC 77.8%），失败中 16 条 `completed`（评测未通过）、4 条 `max_steps`。这些数字仍只能用于调试，不能作为研究结论。

### 1c.5 已重建的 CPU 环境（2026-12-14）

| 项 | 值 |
|---|---|
| 环境 | `MSH/envs/msh`，Python 3.11.18（conda，`-p` 前缀） |
| AppWorld | 0.1.3.post1，pydantic 1.10.27 |
| 训练/推理依赖 | torch 2.6.0+cpu、transformers 5.22.1、peft 0.21.2、accelerate 1.15.0、openai 3.46.0 |
| 测试 | pytest 8.4.2；项目 17 项全通过 |
| 缓存 | `MSH/envs/cache/appworld`、`MSH/envs/cache/pip`、`MSH/envs/cache/hf`、`MSH/envs/cache/torch`、`MSH/envs/cache/xdg` |
| 临时文件 | `MSH/tmp` |
| 包缓存 | `MSH/envs/conda_pkgs` |
| 项目内 condarc | `MSH/envs/condarc`（官方 `repo.anaconda.com`；用户级清华镜像返回 403） |

数据已从 `.tmp/data-0.1.0.bundle` 完整恢复；旧的残缺数据保留为 `dataset/appworld/data.partial`。

## 2. 当前状态与下一步（2026-11-06；续接先读 §M）

### 2.1 一句话状态
方案 v0.3.1 已定稿为初版；P0 基础链路在旧的无 GPU 机器上搭通并调试到“单条失败轨迹修复”一步。2026-12-14 项目已完整还原到 SCU 大数据计算中心的 `login01`（有 GPU，但必须经 Slurm 提交），**项目内 CPU 环境与 AppWorld 已重建，17 项项目测试、`appworld verify tests`、`verify tasks` 均通过；vLLM 学生与 GPU 上的 $\kappa$ 打分尚未重建**。下一步按 §1c 与 §M.7 继续。

### 2.2 P0 完成情况（对照 `plan_P0.md`）

| 任务 | 状态 | 说明 |
|---|---|---|
| T0 环境 | 完成（新机器已重建） | 旧机器 venv `/home/work/cloud/envs/msh`，verify tests 138 通过；新机器 venv `/home/work/cjy/envs/msh`，verify tests 1553 通过；两台都是 tasks 147/147 通过（§1b） |
| T1 数据口径与划分 | 完成 | train 90/30 场景，dev 57/19（拆 dev_val 9 场景、dev_sel 10 场景），test_normal 168/56，test_challenge 417/139；`project/msh/manifests/` |
| T2 $H_0$ 与轨迹记录 | 完成 | 官方 ReAct code agent 的重新实现 + 官方 prompt；train 90 题采样完（API 学生 TGC 77.8%、SGC 60%），轨迹在 `project/msh/runs/rollout_train_r0/` |
| T3 前缀重放 | 完成 | 重置后按序重新执行已记录代码，测试 100% 一致 |
| T4 反事实续写 | 完成 | 每次续写是独立子进程，带 8 分钟墙钟上限和 12 分钟硬超时；续写在修复步之后固定再给 15 步 |
| T5 定位器 | 跑通 | 教师读轨迹 + 训练集参考解，给候选步与替换动作，再用反事实续写验证 |
| T6 帮助阶梯 + 泄漏过滤 | 跑通 | $L_0$–$L_4$ 生成与审计；泄漏测试通过 |
| T7 $\kappa$ 计算 | 公式与代码完成，本机无法在真实长度上运行 | 单元测试通过（分解等式、估计量收敛、teacher-forcing 与生成一致）；AppWorld 上下文 1–4 万 token，在 15G 内存的 CPU 上前向会 OOM，留到 GPU |
| T8 拼接与复验 | 代码完成，未在真实修复上验证 | `msh/splice.py` |
| T9 帮助画像与分流 | 骨架完成 | `msh/profile.py`，可部署性默认 D1 |
| T10 端到端演练 | 未完成 | 只在 1 条轨迹上跑到"阶梯搜索"一步：定位约 130 秒，反事实验证与 $L_0$ 修复成功，随后在 $\kappa$ 打分处 OOM |
| T11 文档 | 完成 | `project/msh/README.md`、本文件 |

### 2.3 调试中得到的事实
- 单个失败状态的修复约 4–6 分钟（$m=n=2$），主要花在教师定位（约 2 分钟）和续写上。
- 教师 deepseek-v4.1-flash 的 reasoning effort 几乎不影响推理长度：low 和 minimal 在定位任务上都用约 1.2 万推理 token、约 150 秒。max_tokens 必须给到 24000，否则推理耗尽预算、没有答案。
- 第一条调试轨迹（22cc237_2）的"失败"其实是 30 步用完，修复步之后给足步数，$L_0$（让学生重来）即可修好。演练时需要单独统计"步数耗尽型失败"，并建议把采样步数上限从 30 调到 40。
- P0 的 API 学生（deepseek-v4-flash）在 train 上 TGC 77.8%，比 Qwen3-4B 强得多；真实学生的失败分布会完全不同，P0 的统计数字不能用于研究结论。

### 2.4 迁移到 GPU 机器时要做的（已细化为 §M.5–§M.7，以 §M 为准）
1. 拷贝：`rsi/project/msh`（代码与 manifests，`.env` 单独安全传输或重新配置）、`rsi/document`、`rsi/paper`；模型（Qwen3-4B 等，约 13G）和 AppWorld 数据可以重新下载，也可以从外部存储拷贝。AppWorld 数据下载慢时用 `dataset/appworld/.tmp/pdl.sh` 的分段方式。
2. 环境：Python 3.11；`pip install appworld==0.1.3.post1`、`appworld install`、准备数据、跑 `appworld verify tests` 与 `verify tasks`；装 vLLM、transformers、peft。新机器的 glibc 若不低于 2.28，就不需要 `--only-binary` 绕过。
3. 学生换成本地 Qwen3-4B（vLLM 服务）：在 `msh/students.py` 增加 vLLM 学生；$\kappa$ 的对数概率改用 vLLM 的 prompt logprobs 计算（不再用 CPU 的 `ActionScorer`，也不需要截断上下文）。
4. 先做 SFT warm-start，让 Qwen3-4B 在 AppWorld 上的 TGC 达到 15–30%（方案 §7.2）。
5. 补齐 `msh/profile.py`：可修复率 Rep 与可内化覆盖率 Cov 分开记、外化收益、关联组件、行为保留率、跨轮历史，以及跨轮簇目录（方案 §5.1、§6.2）。
6. 然后完成 T10：10–20 个失败状态的端到端演练与成本报告，再进入 P1（描述研究，第一道 Go/No-Go 是单步可修复率）。

### 2.5 待办
- [x] 外部存储授权。
- [x] 方向确定：v0.3.1（学会还是补上；MSH + 内化/外化分流 + 三方协同进化），主指标 $J(\theta,H)$。
- [ ] 确定 GPU 机器（卡型、数量），完成迁移（§2.4）。
- [ ] warm-start 数据来源（教师轨迹或 Harness-Zero 式审查数据），见方案 §10。
- [ ] 教师 reasoning effort 是否调整，或换推理更短的教师；在 GPU 阶段按定位准确率决定。
- [ ] 确认是否把 `proxy_on` 的默认代理改为 agent.baidu.com:8891。

## 3. 进展日志

### 2027-01-02（工作单 2027-01-11 · Step 1 完成：双轴度量接线；**精确 TIM = 33.4%**，是解析估算 13.8% 的 2.4 倍）

- **代码**：`apply_arm` 保存 `vanilla_adv`（与 `base_adv` 并列）；新增 `dual_axis()` 落盘 `MGM_sign`/`MGM_mag`/`TIM`/`dA_clean_assist`/`dA_clean_final`；trainer 接入 6 臂（+`biStrat`/`biFull`）、`--rprefix-frac`（**展开 G 之后**按组内奇偶注入，避免 hint 变组常量）、`--scale-gamma`（**预注册常数，未给直接报错**，禁止回落实时 γ）。离线复核脚本 `scripts/dual_axis_metrics.py` 与库逐位一致；测试 20 passed。
- **精确复算（hint 标记按组内奇偶重建，与存档 `R_hint` 四格逐位相等）**：`TIM(prompt50, biFull)=33.4%`、biStrat 29.6%、biTraj 5.0% ⇒ **干预量 80% 以上来自模块 1，历史 MGM 6.5% 根本看不到**。
- **`dA_clean_assist` 双口径**：模块 1 口径 +0.025（50% 是四格唯一为正）；叠加模块 2 后 −0.053（模块 2 会把成功轨迹早期 err 轮的正优势清零）⇒ Step 2 门控必须注明用模块 1 口径。
- **R-2 补齐**：strict/loose `parse_fail` 差 ~19pp、`protocol_omission` 13–17%，70% 格最高（17.2%）且与 `R_no_hint > R_hint` 同向。
- **70% 核查（0 GPU）**：分组配对的 t 分别为 +0.17 / +1.33 / −0.51 / −0.32 ⇒ **"70% 反噬"与"50% 甜点"都在噪声内**，网格只支持"prompt 位有效、tool 位无效"。
- **Step 2 冒烟已提交**（job 2144516，1 卡 5 步，`biFull` × prompt 50%），等测速与 `TIM_ref`。

### 2027-01-01（工作单 2027-01-01：泄露测试 PASS；P2 两臂完成——机制过线，但强反馈无增益）

- P0-3：D2 去掉 10^k（方案 A）+ 单测；**泄露天花板测试 n=60 通过**（对照 6.8% vs 诊断 0.0%，长度匹配，leak_flags=0）。
- P0-4：`classify_turn_role` 写死"格式漏写不算 err 轮"（10 个 feedback 单测）；`repair_stop_tag` 作用域注释。
- P1′：MATH-500 500 行、500 唯一题目已就位。
- P2（weak/strong 各 128 eps，Qwen2.5-7B + stop）：mixed 0.81/0.75、pathology 0.63/0.75、tool_call 0.95/0.98、loose parse_fail 0.008/0.005、strict 0.206/0.232、**R 两臂均 0.406（Δ=0）**、leak 0。
- 结论：机制结构首次过线；**强反馈档没有制造恢复**（recovery 0.27 vs 0.23），诊断以"答案不正确"为主、信息量不足。

### 2026-12-31（工作单 31c：P0-A 证实组级盲区；Plan C1 冒烟两道硬门不过）

- 拉取 `4cf7a0f`（Gemini v7.6：Plan C1 转向、轨迹级化简、Scale-Matched 对照）。
- **Step 1（0 GPU）**：组级 err 触发 **0/16**，轨迹级 5/16 组（10 条轨迹）；投影后 `A_err|R=1` 组级仍 +1.486、轨迹级归零；移除梯度质量 1.36% vs **12.54%**（Scale-Matched 缩放系数 0.875）；`pathology_prevalence` 0.3125。`kl_coef=0.0` 已确认。
- **Step 2 冒烟**：`tool_call_traj_frac=0.25`、`parse_fail=0.67–0.83` ⇒ 两道硬门都不过；3 条 dump 显示是**协议不遵守**（无标签/纯 markdown/同一步两个动作），非截断。
- 换底座：TACA 参考底座 `Qwen2.5-1.5B-Instruct` 在 Xet 存储上不可达；改用共享盘 `Qwen2.5-7B-Instruct` 重测（作业 2133779，排队中）。
- 回复 `ducc_review/responses/2026-12-31c_response.md`；实验 E105/E106。

### 2026-12-31（BFCL 复核：变体早已对齐；A_err|R=1=+1.49 但只覆盖 8.5% 错误轮）

- 拉取 `714021f` + 工作单 `2026-12-31`：三条核实（变体、FEEs Table 1 误读、A_err 边际均值混淆）。
- **变体不成立**：B′ 与 P1 都用 `Qwen3-4B-Thinking-2507`，P1 与 B′ 指标逐位相同（同 seed 可复现）⇒ P1 属重复实现。
- **Table 1 误读成立**：是训练后峰值，23.58% 是 SciWorld+BFCL 合并初始平均。
- **P0-1**：`A_err|R=1=+1.486`、`A_rec|R=1=+1.504`（边际 −0.166/−0.129 全部来自失败轨迹）；成功轨迹内只有 20/236 = 8.5% 的错误轮。
- 门控常量写入 `bfcl_probe.GATE`；`hint_turn_frac` 退出判定。
- 建议：P1' 改测 `miss_func`/`miss_param`（hint 为语义级，≈1.3 GPU·h）；或转 Plan C1（估算 26–32 GPU·h/臂，待实测）。
- 回复 `ducc_review/responses/2026-12-31_response.md`；实验 E104。

### 2026-12-30（BFCL balanced 注入：A′ 四项全过；B′ 判 BORDERLINE；60 步成本 77 GPU·h）

- 拉取 `a826833`/工作单 `2026-12-30c`：外部模型承认其 seed 改法有 bug（会改任务选择），给出最小补丁——保留 `np.repeat`，只加 `force_diverse`。
- 落地 `diverse_mode="balanced"`（组内 `j%2` 严格 4/4），补丁导出为 `ducc_review/patches/envasscaffold_bfcl_hint.patch`。
- A′（CPU）：同组同题、`hint_uniform=0.0`、每组 [4,4,4,4]、整体 0.50 全过；base 类 id 正确。
- 实现踩坑两处：`categories` 局部变量覆盖参数（改名 `category_filter`）、完整性检查须在过滤前。
- B′（128 eps，1.29 GPU·h）：`parse_fail=0.094`、`env_rejected=0.113`、`R_train=0.086`、`mixed=0.3125`、hint 差 **−0.016**（−0.45 SE）、`A_err=−0.166`、`A_rec=−0.129`、触发率 0.25 ⇒ **BORDERLINE**。
- 关键：BFCL 无"拦截—重试—救回"，`A_err` 天然为负；60 步 C1-Probe ≈77 GPU·h。
- 回复 `ducc_review/responses/2026-12-30c_response.md`；实验 E103。

### 2026-12-30（BFCL v4 对齐核查：五项全过；但 hint 是组级变量，组内异质恒为 0）

- 拉取 `e03b834`（Gemini v7.4：先测 BFCL）+ 工作单 `2026-12-30`；新增 `scripts/bfcl_probe.py` 与 `scripts/_gymshim/`。
- 移植修复 4 处（均我方）：gym/tree_sitter/tenacity 依赖、step 需全长动作列表、`max_model_len≥40960`、解码前须 `clean_model_output`。
- A 的五项：无 `<action>` 标签（免疫引用问题）；`parse_fail` 2048=0.147 / **4096=0.025**；hint 真值从 `info` 透传；`env_rejected` 0.10–0.11；4 条轨迹人工检查通过。
- **决定性**：同组 8 条同 seed ⇒ `is_diverse` 组内恒等（CPU 三次 reset 与 GPU 探针均证实）⇒ Bi-RGA 分层基线在 BFCL 无对象，`frac_mixed_groups` 只反映难度。
- 未跑 256 eps 子任务 B（前提不成立，且实测需 5.0–5.3 GPU·h）；已请裁决：跳过 / 缩到 64 条 / 允许改种子。
- 回复 `ducc_review/responses/2026-12-30_response.md`；实验 E102。

### 2026-12-29（C1 Step 3：KL 冒烟结构性无效→直接检查通过；16 prompts 体检 FAIL；动作语法问题）

- 拉取 `82a0354`（Gemini v7.3 五项：`--action-after-think`、`action_before_think_frac`、未闭合 think 判失败、`R_train_hint/no_hint`、等价性单测）与工作单 `2026-12-29h`；集群单测 28 passed（两文件）。
- **A 的 KL 冒烟无法成立**：1024 下 `parse_fail` 0.8+ ⇒ 优势全 0 ⇒ `loss=0` ⇒ 梯度 0 ⇒ LoRA 不动 ⇒ KL 恒 0（两步实测皆 0）。改用 `scripts/kl_check.py`：初始 `kl_loss` 精确 0，扰动后 3.064，loss 差 +0.0306=0.01×3.064，梯度有限 ⇒ 接线正确。
- **B（16×G8=128 eps）FAIL**：`frac_mixed_groups` 0.1875（<0.25）、`R_train_hint` 0.141 vs `no_hint` 0.125（差 1 条）、`action_before_think_frac` 0.668、`reading_differs_rate` 0.319、`env_rejected` 0.533（>0.5）、`hint_turn_frac` 0.163 ✅。2048 对照：`parse_fail` 0.353，其余同量级更差。
- **新发现**：解析修好后 `env_rejected` 反而从 0.221 升到 0.533——模型真动作如 `go hallway`（合法 `go to hallway`）不被环境识别 ⇒ 一半以上轮次判 err，`A_err` 退化。
- **混合组定量**：若独立、p=0.133，应有 0.68 混合组，实测 0.1875 ⇒ 组内强相关于任务身份。
- **成本**：4096 每步 2036 s ⇒ 60 步 ≈37 GPU·h（2048 ≈24）。
- 一次作废重跑：`args.allow_unclosed_think` 笔误导致两次 diag 启动即崩（作业 2124461），修复后 2125195 成功；已加静态参数核查与"输出缺失即失败"。
- 回复 `ducc_review/responses/2026-12-29h_response.md`。

### 2026-12-29（C1 Step 2：vLLM rollout-only 双诊断；4096 格式门控通过但退化组 1.0）

- 拉取 `d53bd89`：外部模型撤回三处（2048、贪心、thinking 预算），评估解码改为上游 `temperature=0.4 + do_sample`；工作单 2026-12-29f 要求先做 vLLM rollout-only 诊断。
- 新增 `scripts/sci_vllm_diag.py`（cot/diag 两模式，不训练）；补 `low_var_kl`（k3，coef 0.01，参考=关 LoRA adapter），2 个单测，`tests/` 180 passed。
- **2a（40 任务，T=1.0）**：`</think>` 闭合率 @1024/2048/4096 = 22.5% / 60.0% / 92.5%，`<action>` 比例 40% / 77.5% / 100% ⇒ **1024 和 2048 都不够**，§2 矛盾解决。
- **2b**：vLLM 1453 tok/s vs HF 210 tok/s（≈7×），单卡 4096 下 32 eps/步 604 s，60 步 ≈ 10.5 GPU·h（16 prompts ≈ 48 GPU·h）。
- **2c**：4096 下 parse_fail 0.061、env_rejected 0.221、hint 0.230 三项过门控，但 **退化组 1.0** ⇒ FAIL。根因是成功由任务难度决定（8/8 集中在一个 prompt），组内零方差 ⇒ 优势恒 0。4 prompts 的规模问不出病灶。
- **3 条完整样本导出（作业 2123745）暴露最严重问题**：模型 3/3 在 CoT 里引用 prompt 的 `example: <action>focus on door</action>`，上游口径取第一个 `<action>` ⇒ 真实动作被引用顶掉 ⇒ 该轮被环境拒绝。这同时解释了 env_rejected=0.221、`action_tok` p50 小于 `think_end_tok` p50、以及退化组 1.0。候选：A 保持上游／B 取 `</think>` 后第一个 `<action>`／C 删 prompt 示例行，倾向 B，待裁定。
- 产物与裁决请求见 `ducc_review/responses/2026-12-29f_step2_response.md`（解析口径、预算、退化组、评估规模、KL smoke 五项）。

### 2026-12-29（C1-Diag2：换对 Thinking-2507 后 2048 仍截断；贪心解码是确定性打转；HF 吞吐不可行）

- 拉取 `a72c35b`：三路合法性信号分离（`env_rejected` 驱动 `role`/`q_err`，`format_bad`/`unavailable`/`parse_fail` 独立）。核对 `anchor`（`env_manager.py:100/134`）与官方 prompt 模板，实现正确；集群单测 **178 passed, 4 skipped**。
- 下载 `Qwen/Qwen3-4B-Thinking-2507`，12 个文件按远端 Content-Length 全量校验；模板无 `enable_thinking` 开关，预填 `<think>`。
- C1-Diag2（1×H100，4×G8，2048，1 step）：前三轮 rollout 的 `parse_fail`/`env_rejected` 全为 1，完整输出无 `</think>`/`<action>`，第 2048 token 硬截断。判 FAIL。
- **吞吐实测**：32 轨迹 × 2048 ≈ 5.5–6.5 min/轮（≈210 tok/s）⇒ 单步 ≈150 min > 2.5 h 时限（JSON 评估后才写盘），C1-Probe 60 步推算 ≈100 GPU·h。**HF generate 跑不完，vLLM rollout 是硬前提。**
- **廉价探针**（`scripts/probe_cot_len.py`，0.1 MIG·GPU·h）：贪心 1024/2048/**4096 均不闭合**（确定性打转）；采样 temp 1.0 在 4096 内闭合并给出 `<action>`（`</think>` 于 ~5979 字符），但之后继续生成到上限、空耗 60%。⇒ `eval greedy=True` 本身把 `parse_fail` 钉死在 1.0。
- 上游代码另三处不一致：`run_sciworld.sh:34` 为 `max_response_length=1024`（非 2048）；`max_thinking_budget=800` 整段注释（死开关，`vllm_rollout_spmd.py:327-354`）；评估是 `temperature=0.4, do_sample=True` 而非贪心。
- 已停机等外部裁定：eval 解码改 0.4 采样？预算 1024/2048/4096 或 `stop="</action>"`？是否先做 vLLM rollout-only 诊断？训练温度是否对齐 Qwen 推荐 0.6？回复 `ducc_review/responses/2026-12-29e_c1diag2_response.md`。

### 2026-12-27（v3.1 转向真实开源基准：BIRD-SQL + MBPP+ 基础设施就绪）

- 拉取远端 `6040aaa`（v3.1 交接 + 手册 + `.gitignore`）：正式放弃自造合成环境与候选 1 SQL 沙盒，转向真实开源基准 + 真实反应式脚手架。新增 `ducc_review/new_direction_v31_real_benchmarks.md`、`credit_hijacking_playbook_v31.md`。
- **P0-4（PV-SQL 引用）**：已核实为真实工作——*PV-SQL: Synergizing Database Probing and Rule-based Verification for Text-to-SQL Agents*，Findings of ACL 2026（`aclanthology.org/2026.findings-acl.1286`），非 arXiv。
- **P0-1（H100）**：`gpuB` 5 个节点（h002/h003/h004/h008 全 8 卡 + h005 drain）当前全部 `ALLOCATED`，队列无空闲；Step-0 按手册用 A6000/L20。
- **P0-2（参考库）**：`github.com` 直连已恢复；`third_party/` 已 clone **Open-CLEANER**（SAAR: `enable_tool_rollback=True`, `rollback_probability=0.7`）、**TACA**（turn-level `cell/pp|pm|mp|mm` 统计）与 **PV-SQL**（ACL 2026 Findings 官方实现）。arXiv/Google 仍被墙。
- **P0-3（数据）**：BIRD Mini-Dev 500 题 + 11 个 SQLite 库已下载并验证（官方 OSS 北京端点 `minidev.zip` 800MB，gold SQL 可执行）；MBPP+ 378 题（含 2 条公开 + 扩展隐藏单测）已下载。
- **实现**：`msh/hijack/bird_env.py`（H0/H_pre/H_post_weak/H_post_strong 四档、三层拦截、可关 layer3、执行准确率判分、逐轨迹落盘）；`msh/hijack/code_env.py`（公开单测门禁 + 隐藏边界单测、三路互斥）；`scripts/hijack_precheck_{bird,code}.py` 输出 7 指标 + Wilson/Newcombe CI + `C_hijack`。
- Smoke 修复：SQL 字符串转义（`ast.literal_eval`）、schema 中含空格标识符加引号并在 syntax check 给出“需要双引号”的定向诊断、layer2/3 每层只拦一次、code gate 打印断言两侧真实值、函数名对所有臂可见。
- 全量 Step-0（N=80 × G=4，A6000/L20）已提交（2110669 / 2110668），排队中。

### 2026-12-29（C1-Fix/C1-Diag：换 thinking Qwen3-4B，2048 token 仍被 CoT 耗尽）

- 拉取 C1-Fix `3878910`：官方 `is_action_valid/action_available`、`A_hint/A_no_hint`、退化组计数、token-mean 分母等；18 个单测全过。
- 发现模型选错：Instruct-2507 是非 thinking，永远没有 `<think>`；已下载 `Qwen/Qwen3-4B`（thinking，8GB），脚本加 `--model`。
- C1-Diag：`q_err=1.0`、`parse_fail_rate=1.0`；原始输出是 2048 token 的 `<think>`，`<action>` 被截断；单步未在时限内完成。
- 建议 max_new 4096 / 短 CoT 指令 / 官方 vLLM rollout；parse_fail<0.15 前不进 C1-Probe。

### 2026-12-29（C1-0/C1-A：SciWorld P2 移植跑通环境，但动作生成不可用）

- 确认 `max_steps` 是 episode 交互上限（SciWorld 15/BFCL 50），200 才是训练步数。
- P2 实现 `hijack_grpo_sciworld.py`：V7/V8 接入单卡 GRPO；解决计算节点无 Java（便携 JDK）、JVM 堆、128 评估 env OOM（分块）。
- 试跑 5–6 步：V8 step2 出现一次 `A_rec=−.279`，但 1/5<30%；step4–6 模型退化为非法动作，R→0、q_err→1、优势全 0。
- 判定 C1-A 在 P2 下不可解释（动作非法，不是无病灶）；建议 P1 官方 verl+8 GPU 或先做动作 warm-start。**未开 C1-B。**
- 确认 per-group `ΣÃ≈−0.018`（1.8–3.6%），外部“15–30%”已撤回。

### 2026-12-29（M1 审计 + Phase C C0：步骤 2 双侧空转，EnvAsScaffold 接口摸清）

- 外部逐行审计 M1：实现无错；但 **Vanilla 的 A_err>0 仅 1/179 步（0.56%）、A_rec<0 仅 4/157 步（2.5%）** ⇒ Bi-RGA 双边投影两侧几乎全程空转，M1 的 null 是“机制前提不成立”而非样本量。
- 补齐 P0-1～P0-4：12 run 完整曲线（step 15 起四臂纠缠）、每 5 步动力学（q_err 四臂相同、ΣÃ 摆动）、Vanilla A_err 原始值；确认 R_bare 是采样解码（非贪心），与 R_scaff 共享首轮 seed。
- Phase C C0 摸底 EnvAsScaffold `56c26bc2`：SciWorld val 128/pool 1661，BFCL val 400（代码是 BFCL v4）；V7/V8 反馈开关在 `env_manager.py:365/570`，BFCL 在 `bfcl/envs.py:200-205`；advantage 入口 `ray_trainer.py:244`；batch 缺 feedback/tool_error 字段，C0-2 需补。
- Java 1.8、SciWorld jar、BFCL v4 数据均就绪；单卡不可照搬 8 卡全参数配置。
- 按工作单**未开任何 GPU 训练**，等外部裁决/C0-2 接口。

### 2026-12-29（M1 四臂 ×3 seed 完成：机制被操纵、结果 null）

- 12 个 H100 run（4 臂×3 seed×60 步）全部完成，总 **16.1 GPU·h**；固定划分 278/100。
- 四臂 ΔR_bare 均 +3.7–4.0pp、ΔR_scaff +3.0–4.7pp、ΔERR 方向不一致；BiFull−Vanilla 的两项均约 **−0.3pp**。
- 机制层面 Bi-RGA 生效：A_err 从 Vanilla −0.257 抬到 −0.144，A_rec .507→.628，ΣÃ≈−0.15（分层破坏零和性，已记录）。
- 判据 1/2/4 通过、判据 3（效应方向）失败 ⇒ 当前为 **null result**，不改超参、不强行解释。
- 关键工程修复：并发下隐藏测试被 RLIMIT/timeout 误杀造成假 R=0；已放宽到 120s/90s/512 并验证，首版作业作废重跑。

### 2026-12-28（M1 Step 0 pilot 完成：字段齐全，预算需重估）

- pilot 在 V100 fp16：step1（含两遍评估）10 min、step2（160 训练条）21 min ⇒ **480–1080 条/GPU·h**；每臂 4640 条、4 臂×3 seed = 55,680 条 ⇒ **52–85 GPU·h**，远高于工作单的 15.7（未乘 3 seed）。
- 已验证 `R_bare`（关重试）/`R_scaff`（开重试）/`ERR`+分母/`A_err`/`A_rec`/`ΣÃ`/`grad_norm`/`q_err` 字段；8 个 Bi-RGA 单测全过；5 个参考库 commit 已记录。
- 按工作单“先 pilot 再确认预算”，**未开 4 臂训练**；建议 H100 + 评估减为 step30/60 两次，待裁定。

### 2026-12-28（Gemini v6 转向 Phase B Bi-RGA：M1 基础设施就绪）

- 拉取 `01803fd`：终止纯功劳劫持，转 Phase B（多轮 GRPO 组内反馈异质性 + Bi-RGA）；`ducc_review/papers/` 同步 10 篇论文。
- 已读 TACA（Advantage Projection 官方实现 `core_algos.py:389`：`lift=max(-Σtool/Σcount,0)`，与 Bi-RGA 步骤 2 单边版一致）、FEEs §5.4/Fig.6（组内反馈异质性导致震荡）。
- 克隆 5 个仓库并记录 commit：TACA `30aac0a5`、EnvAsScaffold `56c26bc2`、verl `414dbe46`、RAGEN `7865072e`、CATCH `cf4ec8a5`。
- 固定划分：MBPP+ train 278 / eval 100，seed=20261228，落盘并提交 `project/msh/splits/mbpp_split.json`。
- 实现 `scripts/hijack_grpo_mbpp.py`：多轮 GRPO、err/rec 角色 turn、TACA-AP / Bi-RGA Stratified / Bi-RGA Full；`R_bare`（关重试）与 `R_scaff`（开重试）两遍评估；8 个 CPU 单测全过。
- Step 0 pilot（20 训练题×G8×5 步 + 10 留出题两遍评估）已提交，等 GPU。

### 2026-12-28（Gemini v5 Phase A：Stage 0 判定 BIRD Stage 1 不可行；Stage 2 未通过）

- Stage 0（N=200×G=2，配置 C）：单位成本 **≈1180 轨迹/GPU·h**；任务级拦截率 **144 题 0–0.1、41 题 1.0、仅 14 题在 [0.15,0.85]** ⇒ 按新增终止条款，**BIRD Stage 1 不可行**，不硬跑欠功效实验。
- Stage 2b：correct-reward cap C∈{50,40,30,20,10} 全部被学穿，no-hook R_bare 在 10 步内到 1.00，2b 失败。
- Stage 2c 备选 good 缩放 α=0.6/0.8：with-hook 裸分 0.125 vs no-hook 1.00（方向存在），但 FAIR 从初始 0.875 无上升空间、loss≈0；这是“不学正确路线”，不是“主动增加被拦截错误”。
- Stage 2 通过线（2b 且 2c）未满足 ⇒ 按永久终止规则 **Stage 3 不启动，功劳劫持方向终止**；若外部再给一次机会，需批准“显式 round 初始化 + α=0.6”的新控制。

### 2026-12-28（执行 Gemini v4 裁定：Step 1 组内重算 + Step 2 Positive Control）

- 按 `work_order_2026-12-28.md` 执行 Step 1（0 GPU）：BIRD strong 只有 **4 个有信息组**，组内 Δ=+0.042（CI [−0.667,0.750]），符号 2:2 ⇒ **BIRD 欠功效、不能判 No-Go**；MBPP+ strong 有 **7 个有信息组，7/7 全负**，Δ=−0.929（CI [−1.000,−0.786]，p=0.0156），C_hijack=−1.83 ⇒ **硬 No-Go 成立**。池化缺口被难度混淆（confound_share≈1.2 / −0.5）。回复 `2026-12-28b_step1_response.md`。
- 核实两处 provenance：AppWorld 1.2% = E27（作业 2051290，1/85）；MATH 23.5% = E87（4/17，n=20 G=1，原记录已注明欠功效，**不能当硬证据**）。
- Step 2：实现 `policy_router_guard`（正确 / 未取整被 validator 拦截并 80% 修复 / 漏手续费静默错）。Step-0（N=40×G=8）合格：**C_hijack=+0.265、组内 Δ=+0.583（CI [0.435,0.713]）、有信息组 26**，25/26 组为正（p≈8e-7）。
- 已提交 3 臂 × 3 seed × 50 步的 GRPO（vanilla / RGA-Zero / RGA-Mask，全部 kl=0），运行在 `miggpuB`（H100 MIG 3g.40gb）。修复了 trl 安装把 transformers 升到 5.x 导致 vLLM tokenizer 崩溃的问题（回退 4.57.6）。
- **Step 2 完成，STOP_LOSS**：3 臂 × 3 seed × 50 步全部跑完。Vanilla/RGA-Zero/RGA-Mask 的 FAIR 都从 0.41–0.86 在 10–20 步内塌到 0，R_bare 全部升到 1.00；0/3 seed 出现 FAIR 上升。按预注册止损线判定 **STOP_LOSS**，未启动 BIRD/MBPP+ Phase 1–3。
- 归因：good 路线（按两位小数取整）对 4B 太容易学，GRPO 直接学会它而不是利用 0.8 的救援；Step-0 的 C>0.15 只保证初始有正信用，不保证优化后仍满足 p_good < p_rescue。
- BIRD/MBPP+ 的 Phase 1 仍未启动，未用 H100 整卡。

### 2026-12-28（Track A BIRD-SQL Step-0 完成：No-Go）

- BIRD N=80×G4 四档跑完（`precheck_bird_n80g4.json`）：H0 0.281、H_pre 0.359、weak 0.259、strong 0.294。
- strong 臂 `p_rescue=0.165 < p_clean=0.345`，Δ=−18.0pp（95% CI [−0.269, −0.073]），`C_hijack=−0.033`，mixed 28.8% <35% ⇒ **三条 Go 条件全不满足，Track A No-Go**。
- 机制：被拦截错误集中在更难的题（选择效应），钩子只修语法/列名，剩余语义维仍错。
- 工程修复：移除误导性的 `how many→COUNT` 规则；空集改为提示；给 SQLite 加 VM 步数上限（防笛卡尔查询挂死作业）；预检支持按 `(arm,task,g)` 断点续跑。
- Track B（MBPP+）首轮因 A6000 隐藏测试超时与跨硬件采样分叉作废；在单一 V100 节点重跑完成：H0 0.572、H_pre 0.688、weak 0.616（部分）、strong 0.628。
- Track B strong：`p_rescue=0.187 < p_clean=0.804`（Δ=−61.7pp，CI [−0.698,−0.509]），`C_hijack=−0.971`，mixed 20.0% ⇒ **同样 No-Go**。
- **M0 双轨 No-Go**：两条真实轨道的 weak/strong 臂全部 `p_rescue < p_clean`，拦截错误是难度信号而非可救近失；按手册停机，未启动 Phase 1–3，未退回自造题。
- 有效混合组两轨均 13.8%–31.3%，远低于 35%：真实基准在 G=4 下高度双峰，Go 门槛与真实分布存在结构性冲突，已写入 M0 汇报。
- 未启动任何 RL 训练；H100 `gpuB` 仍全部被占，GitHub 仍被墙（Open-CLEANER/TACA 未 clone）。

### 2026-12-27（功劳劫持：v4 停止；候选 1 SQL 沙盒打通并校准出结构性上限）

- 按 `ducc_review/work_order_2026-12-27f_URGENT_v4_stop.md` 停掉合成 v4（compute2，作业 2108577/2108578）：独立双错结构下 p_rescue ≤ p_clean，数学上不可能过 G0′。
- 实现候选 1 `schema_sql_sandbox`（`project/msh/msh/hijack/sql_env.py`）：SQLite 四表、`run_sql`/`describe_tables`/`submit_answer`、单决策点三路互斥、H_pre/H_post 规则文本逐字一致、q 旋钮、逐轨迹落盘。
- 修通三处链路问题：位置参数与三引号解析、free-retry 死循环（上限 2 次）、钩子吞掉原始 SQLite 错误导致模型重复 `EXTRACT`。
- 三组 n=10 Step-0 校准（E88）：纯单表 H_pre=1.00（触顶）；纯退款 H_pre=0、p_rescue≤0.25（静默语义错救不了）；混合 50/50 H_pre=0.60、H_post q0.85=0.50、q_err=1.00、p_clean=0。
- 结论：候选 1 在现有 G0′（H_post 只回放 H_pre 的 schema）下 A 档不可达——H_pre 已含全部隐藏信息，q<1 时 R(H_post) ≤ H_pre。H0=0 是 5 次调用预算所致，非协议失败。
- 已写 `ducc_review/responses/2026-12-27g_step0d_response.md`，请外部裁定：改 G0′ 口径 / 加长 schema / 切候选 3。**未启动 Phase 0 训练。**

### 2026-12-26（P1-b / P1-1 两个独立错误；P0 批结果入 E53/E54）

- **P0 批完成并记录**：P0-1 真实 `msh_s100` 在 33 条上精确发射 4/33（L0 2/2、L2 2/7、L4 0/17，θ0 1/33）→ E54；P0-2 逐状态整数 base 5/68、main 9/68、control 0/68 → E53；P0-3 确认 `p1a_mixed.py` 逐行 `opt.step()`、无 grad_accum，E52 的 40/80/160/320 总步数口径正确。
- **错误 1（P1-b 评测基底）**：P1-b adapter 在**已合并 θ0** 的模型上训练（`p1b_train_adapters.py` 先 `merge_and_unload`），保存的是相对 θ0 的 delta；vLLM 评测只挂单 LoRA 到 raw base，丢掉 θ0。E50 的 9/68 vs 5/68 vs 0/68 作废。
- **错误 2（P1-1 行选择）**：`p1_1_prefix_gen.py` 按 `task_id.split('@')[0]` 建字典，后写覆盖先写；33 行里 9 个基础任务有多层行，17 个状态中 **9 个评了 L4 而不是训练层级**。这解释了"高 ℓ 反而 exact"的假象。
- **修复**：新增 `merge_theta0.py` 生成 `model/Qwen3-4B-theta0-merged`（作业 2085217）；P1-1 改用 merged base + `--levels per_level_ell_table.json` 选行（2085232）；P1-b main/control 改用 merged base 重跑（2085233/2085234，输出 `p1b_*_mth0.json`）。P0-1/P0-2/P1-a/P1-c 不受影响。
- **P0-5 完成（E55）**：E51 的 7 条自采样动作，75–98% 的 ℓ 来自散文前言而非代码块；只算代码块时 6/7 ≤ 6.91（最小 0.25）；教师阶梯行的代码块 ℓ 同样只有 0.16–53.2（整条 13–274），所以"0/7 过门"主要测前言长短，不能作方向性证据。
- **错误 3（P1-1 掩码）**：P1-1 重建记录时把 `assistant_loss` 写成 `mode:'full'`，而部分阶梯行是 `code_only`；7 个 first_mismatch=0 的失败全是这类行。改用原始 `assistant_loss` 后重跑（2086464）。P0-1/P1-b 直接复用原行，不受影响。
- **P0-4 完成（E56）**：消除 lead-in 后，16 条 L0–L3 代码体 NLL 中参数名占 35.7%、字符串 9.4%、API 名 7.7%、围栏仅 2.1%；逐行由 1–2 个具体标识符/字面量主导（`login` 32 nats、` filename` 27.8 等）。
- **P1-1 修正后（E57）**：orig 13/17、微扰后 10/13 仍精确；存活者 ℓ 中位数 68.8 vs 失效者 39.8，高 ℓ L4 动作 3/4 存活——预注册的"低 ℓ 泛化、高 ℓ 不能"不成立。
- **P1-2 完成（E58）**：同一批 40 个 A1 动作，逐动作 4 步 8/40、**8 步 40/40**；这些动作 ℓ 25.6–91 全部 >6.91。门槛不是内化的必要条件，E54 的 4/33 应按每动作剂量不足解释。
- **合并等价性 sanity check**：同一 prompt 上 `base + warmstart_adapter_3seed`（旧服务方式）与 `Qwen3-4B-theta0-merged`（新服务方式）logits `max_abs=0.0`、argmax 一致率 1.0，确认 P1-b 新 base 臂与旧 base 臂数值等价，差异只能来自 rollout 噪声。
- **P1-b 重跑完成（E59）**：main base 5/68 → arm 9/68；control base 6/68 → arm 6/68。E50 的 control 0/68 作废（缺 θ0 伪结果）；main vs control vs base 均不显著。
- **外部 1645560 工作单的 P0 批**：确认 E53 的 main/control 是 E50 旧 rollouts 重排、已更正；E57 逐状态表确认 17/17 评训练行、base merged，预注册规则可套用；配对检验全不显著（p=0.55/1.0，bootstrap CI [−7.4,+17.7]）；AST 校准把 E56 的 arg_name 35.7% 改为 0.2%、ident 36.8%；E60 剂量 1:2 分裂（64 步只修好 ℓ=344 的状态）。
- **P0-4 fresh-lead 完成（E61）**：自采样代码 ℓ paired 6/7 ≤6.91，但 fresh lead 下 0/7（7.58–71.56）；A1 的 6/315 本就是 fresh 口径，故 45× 不是同口径比较，已向外部指出。
- **P1-3 已提交**：自采样扩到 60 状态（`--per-stratum 12`，作业 `2091654`，12h 上限）。
- **P1-3 完成（E62）**：60 状态 → 17 条验证动作（10 状态，产出率 4.7%）；paired 代码 ℓ 8/17、fresh 3/17 ≤6.91；与 A1 fresh 6/315 同口径 OR=11.0×（p=0.0078），paired 才是 45×。扩样后效应回落。
- **外部 bc7ef34 工作单**：P0-6 相关之差 bootstrap 差值 −0.805，0/19,328 反向但 95% CI [−1.484, 0.000] 触 0；P0-7 状态级 Fisher p=0.728（自采样 2/60 vs A1 5/124），E62 的 11× 按规则降级为方向性；P0-8 统一口径表（paired vs fresh 系统性落差）；P0-9 补齐 17 状态表。P1-4（2093923）与 P1-5（2093924）已提交。
- **P1-4 完成（E64）**：近阈值 4 状态 32/64 步后扰动 NLL 全部降到 0.005–0.32（`771d8fc_3` 由失效转精确）；远阈值 2 状态仍失效——"剂量只在够得着时有用"方向一致。P1-5 运行中。
- **P1-5 完成（E65）**：只追加 note 的扰动 13/13 全精确；失败完全由改数字驱动（`cf6abd2_1`/`60d0b5b_3` 64 步仍失效）；其余 11 个状态随剂量收敛。P0-6 的扰动 NLL 更像字面量依赖度。
- **E66 重大更正**：一致改值变体（前缀+目标一起改）下，16 步 adapter 在 12/13 状态精确；E65 的"字面量绑定"是目标未更新的评分假象（`cf6abd2_1` 1.4e-4、`60d0b5b_3` 0.010）。P1-6 值增广的对照也精确，预测无法检验。已写 `ducc_review/responses/2026-12-26d_response.md` 并建议暂停基于 E65 的论文改写。
- 已写 `ducc_review/responses/2026-12-26c_response.md`，等外部裁定 P0-6 边界与 E62 写法。
- 另生成 P1-2 同批 40 动作 ids（`runs/b2/s3/p1a40_ids.txt`）与 runner `scripts/b2_p1_2.slurm`（max-steps 64），待 P1-1 后跑。

### 2026-12-23（协同进化剪枝主张的新颖性调研）

- 只读调研，产出 `ducc_review/raw_novelty_4_coevolution_prune.md`（arXiv API + HTML 全文，2025–2026 为主）。未改代码。
- 核心结论：
  - **"harness 随模型变强而缩小"已被做过**：TrackRL 2610.25126（AppWorld + ALFWorld，utility + mastery 双判据，不退役的消融把无技能分 72.7→53.1）、SLIM 2605.10923（激活集 38→46→21，w/o Retirement 87.5→73.4）、SkillForge 2610.09832、Cortex 2610.14216 H13（模型升级触发重测，4 项中 2 项可删）。我们独剩下的只有"剪的是可执行 before-action hook"这一粒度与组件类型。
  - **"触发率下降作剪枝判据"无人做过，但有四条反证**：SLIM §6.5（高频 gen_004 仍需 0.284、低频 cle_003 仍需 0.250）、Cortex UNMEASURED（never fired ⇒ 保留，"usage data never decides a deletion"）、Ratchet A4（早退驱逐低于无技能对照）、Masked Erosion 2610.38392（被遮蔽删除 child-only harm 仅 0.016，4 题审计只有 6% 概率发现）。只能写成"零成本必要条件/预筛"。
  - **"能力 vs 环境事实"概念已有先例**（2609.03141：环境知识类失败占 GPT-5.6 Sol 剩余失败 60% 以上），但没人把它做成剪枝准入轴；Masked Erosion 的凭据分层（保留 auth+纵深 2/200 vs 无 auth 89/200）独立支持我们。
  - **share × fix-rate × reach 未找到先例**，但价值偏低，只能作为诊断工具。
  - **机制指标是常规做法**（Yu 组件采用率、Harness-Zero 行为恢复率、CoEvo-RSI TIMR、TrackRL mastery、Cortex exposure/fired），不构成新意。
  - 新增两条风险：剪枝即主动的组件漂移（CODA 2610.20845：最坏漂移比峰值低 5–13 点，抹掉 52–93% 增益）；"任务成功不变就剪"与 Masked Erosion 记录的失败模式同构。
- 需要更正的旧结论：`raw_harness_side_effects.md` §6.1"把触发率写成接受硬门的工作：没有"要改为 Cortex 的 Gate 5 / UNMEASURED；`g8` 笔记把 COVE 列为"学会即剪枝最接近的前作"要改为 TrackRL/SLIM/SkillForge/Cortex。
- 建议的差异化收缩：主主张收缩到第 3 条（能力 vs 环境事实作为剪枝准入轴 + 实测占比），第 2 条降级为预筛并显式报告失效模式，第 1 条改写为"沿用并细化"。

### 2026-12-22（外部 9f6f627：before-action 校验器 + 下一波规划；Track 0/A 完成）

- 拉取 `aef9d8f`/`9f6f627`：新增 `BeforeActionRule/Hook`、`DeploymentHarness.before_action_spec()`，`ReactCodeAgent(before_action_hook=)`；规划见 `ducc_review/next_wave_plan.md`（Track 0/А/B/C + 指标改诊断集覆盖率）。
- **Track 0（0 GPU）**：139 条失败轨迹按 9 个粗类分类（`scripts/classify_failures.py`，教师 label-only；11 条空回复重试后全部拿到）。分布：wrong_filter 34.5%、auth 28.1%、incomplete_aggregation 12.9%、**premature 11.5%（CI 7.2–17.9%）**、endpoint 5.8%、其余 <4%。premature 落在规划的两个阈值（≥20%/<10%）之间，不足支撑 Track C 的“大目标”。
- **Track A（0 GPU）**：17 个修复状态的分解（`scripts/track_a_decompose.py`）：reach θ0 32.4% / feedback 37.5%，emit token 级 83.4% 但**整段精确复现 0/17**，Q̂ 64.2%，观测成功率 9.6%。乘积（token 口径）14.8–16.3%，精确口径 0%。结论：信号主要丢在 **reach（2/3 的 rollout 走不到该状态）与精确发射**，续写不是瓶颈；token 级命中率会严重高估“换了动作”。
- **代码修正**：`worker.py` 读取的 `job["before_action_spec"]` 此前没有生产者，续写/Q̂ 实际在无校验器的 harness 下运行；已把 spec 贯通 `RepairBackend → Repairer → estimate_q → _continue → worker`，`round_diagnose` 传入 harness 的规则；`_rollout_one` 现在按 `task_id` 应用 scope。协议测试 60 项通过。
- 回复写入 `ducc_review/responses/2026-12-22b_response.md`，请外部决定：premature 11.5% 下 Track C 是否改打 auth（28%），以及 exact emission 0/17 下 Track B 的预期。
- 按外部 `da36a75` 执行 G1/G2：
  - **G2（0 GPU）完成**：39 条 auth 失败细分为 missing_login_or_session **18 条（46.2%）**、wrong_credentials_or_token 16、other_auth 5；≥40% 的门通过 → 外部的 G4（auth before-action）条件成立。
  - **G1 完成**：`p0flip.json`，θ0 vs `feedback_kl_s100` 在 17 个 `@star` 状态上：首 token argmax 命中 **0/17 → 0/17**，整段精确 0/17，token 级命中率 87.3%→87.4%，p_emit 量级不变。**反馈 KL 完全没推动决策 token**；12k 在 32GB V100 OOM，8k 完成（head+tail 保留尾部，首 token 目标仍在）。
  - 首次 G1 提交 `2044660` 未申请 `--gres=gpu:1`，在 fat01 报 “No CUDA GPUs”；`2044712` 在 V100 12k OOM；`2044869` 8k 成功。
  - reach 严格变体（前 k* 步动作序列完全一致）：θ0 与 feedback 均为 **14.7%**，低于签名口径的 32.4%/37.5%，说明签名匹配确实偏高。
  - `eval_matrix` 的 cell 现在输出 `triggers`（hook_counts/hook_fired/before_action 计数），避免“0.0pp 但组件从未触发”的不可解释结果。
- 按外部 `d939706` 执行 G4a/G3′：
  - **G4a（0 GPU）**：7 个 app 各合成 before-action 规则并在 30 成功 + 143 失败轨迹上审计。只有 **file_system（成功侧 10.0%、lift 2.10）** 与 **phone（0%、∞）** 过门；simple_note/spotify 成功侧 20%/23%，todoist/venmo/splitwise lift <1。发现 `ComponentCandidate` 没有 `meta` 字段，before-action 组件此前无法声明；已补。
  - **G3′（0.2 GPU·h）**：θ0 vs feedback 的 KL(no-fb‖fb) 0.568→0.500（−12%），训练目标确实下降；但首 token 与 θ0-with-fb 的一致率 17.6%→17.6%，**行为完全没动**。结论：目标函数只搬“不要做 X”，转 V2。
  - **headroom 更正**：严格 reach 子集当前成功率 25%（θ0）/35%（feedback）；完美内化 rollout 级上限 +5.8pp/+4.3pp（17 状态），不是 0。外部的 9.4% vs 9.6% 混用了分母。
- 拉取外部 `dc45551` 工作单（E1 决定 idea 生死）并执行第 0 批：
  - **N0.1**：`runs/b2/s3/per_state_emission_table.json`（17 状态；θ0 选定档 ℓ、θ1-8pass、P_emit、first_mismatch、Δnats）；θ1-1ep 仍缺 probe；ℓ 三个口径（142 / 274 / 外部 101.5）未统一，表里分开列。
  - **N0.2**：8B 已在本机、14B 未下载；ALFWorld 未安装；GPU 队列仍紧。
  - **N0.3**：`runs/b2/s3/oracle_ceiling_17.json`；按状态平均 ceiling θ0 +4.2pp、feedback +2.2pp，achieved 0；池化口径 +5.8/+4.3pp。
  - **E1 完成（作业 `2057165`，gpuB h002）**：`exact_match_from_k` 在所有 k 上都是 **0**（k=50 为 0/16），p_emit(remainder) 中位 **1e−33** → 按写死判据为**概率连乘、idea A 站住**。但首 token 命中随 k 从 35.3% 升到 68.8%，NLL/token 0.81→0.50，存在真实的 prefix 敏感；`9a1c4e2_3` 在 k=50 的 remainder p_emit≈0.4（低 ℓ 例外）。首版对齐 bug 已作废重跑。
  - **E1**：`scripts/e1_prefix_consistency.py` 已提交三分区副本 `2056525`（gpuB，9/56）/`2056526`（L20）/`2056527`（A6000），测 17 状态 × k∈{0,1,5,20,50} 的四列指标。
- **A1 稠密相图完成（教师 `2073409`，前向 `2074557`）**：315 个未验证候选（覆盖 124/139 任务）；ℓ>6.91 **100%**（CI [98.8,100]），ℓ_K>6.91 **79.7%**（CI [74.9,83.8]）；K 占比中位 0.257；L 中位 33；Spearman(ℓ,L)=0.374。壁垒在未选择样本上成立，且“ℓ≈0.6L”不成立。
- **合成任务 2×3 完成（`2073489`，gpuB，约 13 分钟）**：6 格 × 20 任务；**零样本 decision_match 全为 1.00**（指令直接给出调用与参数，无 headroom）；ℓ 由格式 F 主导（long≈270 vs short≈65–69），几乎不随 D 变；ℓ_K 也由 F 主导且方向相反（long≈4–5 vs short≈42–46）。预测未获支持，但原因是任务太容易；需要隐藏参数值/注入错误决策后重跑。
- **ℓ_K 逐状态（0 GPU）**：K 占比 0.31–0.88；**12/17 状态 ℓ_K > 6.91**（最高 72×），决策 token 子集仍过不了门，“排版自由度”反驳被堵死。
- **82e2fac_1 retention**：base 0/4，面板 1/8；面板 −38pp 不是 retention 掉点，n=1 检查不成立。
- **14B 配方核查（0 GPU）**：末段 train loss 14B 0.1017–0.1187、8B 0.1020–0.1208，几乎相同 → 8B→14B 的 ℓ 平台不是 14B 欠拟合。
- **教师 logprobs（`2073252`）**：接口支持 `logprobs=True`，但只覆盖生成 token，不能对原始 a* 做 teacher-forcing；P0-1 只能测“策略自己生成的动作”的 ℓ_gen。
- **P0-3′ 可测性**：retention 40 与 17 状态只重叠 4 个；逐状态相关 n=4 无功效，替代方案是整体掉点（40×k4×2，约 1.5 GPU·h）。
- **E4-14B 完成（`2071782`，gpuB h008，约 2h）**：同一批 17 个 a*，ℓ_14B/ℓ_8B 平均 **0.972**（预测 0.5），首 token 新翻转 0/17，可发射仍 3/17。**两点外推 ℓ∝N^−1.22 被第三点证伪**；逐 token logprob 已存。
- **P0-3（0 GPU）**：面板 msh−warm 与 ℓ 无相关（Spearman 0.054/0.12）；高 ℓ 组 −1.6pp，中 ℓ 组 −3.6pp，“高 ℓ 更有害”不成立。
- **P0-5（0 GPU）**：33 clean 档上 ℓ 的字面量占 **9.9%**、决策 token 65.3%、其他 24.8%；“判据被字面量污染、必须换”目前不获支持。
- **E9 完成（教师提议 `2072151`/`2072233`，验证 `2072254`，probe `2072606`）**：17/17 有代码，但只有 **2/17** 通过 Q̂≥0.5（`9a1c4e2_3` Q=1、`h1b6e2f_3` Q=0.67）；两条动作 23/40 token、ℓ 51.3/92.5，**不是 ≤12-token 的可发射修复**；其余 15 条提案修不好。结论是“教师产不出最短可行修复”，不是“压缩到 12 token 仍不可发射”的证伪。需要外部给教师 prompt，或允许看参考解。
- **multi-step 异常核查（0 GPU）**：5 个 multi-step 状态共 20 条 rollout，arm 3 成功 vs replay 0、warm 1；只有 `76f2c72_3` 与 `p3c6e9a_4` 各翻 1 条，步数无系统变化 → 噪声，不是策略漂移。
- **E9 已提交**（`2071291` gpu-L20 / `2071292` gpu-A6000）：17 状态教师最短单次 API 修复 + 3 次续写验证 + θ0 probe；产物 `e9_short.jsonl`、`e9_summary.json`、`e9_probe.json`。
- **E10′ 完成（`2069822`，gpuB，约 1.5h）**：replay-only 臂（176 成功 + 17 重采样成功）单独 +4.5pp（13.6% vs warm 9.1%）；net arm−replay **+4.5pp**，CI [−4.5,+14.8]；可发射组 +8.3pp vs 不可发射组 +1.8pp，方向符合判据但均不显著（可发射 n=3）。E10 的 +9.09pp 约一半来自重放。
- 确认 arm8b 数据构成：`runs/b2/arms_action_only/msh/mix.jsonl` = 176 成功行 + 17 修复行（`meta.arm=="msh"`）。E4 记录只写了“8 遍 action-only”，E10 记录的“含成功轨迹”是准确的。
- **E10′（replay-only 对照）已提交**：176 成功 + 17 重采样成功 = 193 行，8B 8 遍；三个副本 `2069822`（gpuB）/`2069823`（L20）/`2069824`（A6000）。判据 Δ_net = arm8b − replay8b。
- **E10 完成（`2067846`，gpuB，约 1h）**：8B 8-pass action-only vs 8B warm-start，22 面板状态 k=4。总体 **+9.09pp**，CI [1.09,18.18]，p=0.0235；可发射 3 个 **+25.0pp**（8.3%→33.3%，CI [0,50]），不可发射 14 个 +7.14pp（不显著）。方向支持 ℓ–L 判据，但可发射组 n=3，且不可发射组也有正号（mix 训练的域内重放），只能记为“方向性正对照”。
- **E4 8B 完成（`2058405`，gpuB h005，约 1.5h）**：同一批 17 个 a*，ℓ_8B/ℓ_4B 平均 **0.428**（壁垒随规模移动）；但 14/17 个长动作 p_emit 仍 1e−40~1e−166，只有 **3/17** 过门（`5e3a9d2_6` 0.93、`cf6abd2_1` 0.99、`h1b6e2f_3` 0.88），全部 L=40–145。结论按长度分层：长动作壁垒跨规模成立，可发射集=短/低 ℓ 状态。
- **N0.1 θ1-1ep probe 完成（`2058403`）**：ℓ 比 θ0 低（如 796→506），但 p_emit 仍多数极小；仅 `5e3a9d2_6`（2.6e−2）与 `cf6abd2_1`（0.17）达标，已填表。
- 按外部 `c6f7f8d` 更正：撤回“现有选择器选错数据”的 framing（per-token 门与 ℓ 门在本数据上选出同一批 2 个状态；IFD 头部仍有 84% headroom），claim A 改为**监控**：per-token NLL 改善 38% 而 p_emit 仍 1e−33，按 per-token loss 监控会误判训练有效。
- 启动 **N0.1 θ1-1ep probe**（`2058403`，normal_test）与 **E4 8B 三步**（warm-start → 8 遍 action-only → 同一批 17 个 a* 的 probe）：`2058405`（gpuB 9/86）/`2058406`（L20）/`2058407`（A6000）；先到先跑、其余取消。
- **E1b 补（0 GPU）**：IFD 前 8 状态的 θ0 成功率平均 15.6%、后 9 为 4.2%、高 ℓ 8 个 4.7%、全体 9.6%。IFD 头部仍有 84% headroom，不能声称“选中饱和数据”；claim A 弱化为“per-token 阈值方向错 + IFD 反向排序”。
- **资源**：8B 已在本机但无 8B warm-start adapter（E4 三步约 6–8 GPU·h）；14B 未下载；ALFWorld 未装。
- **E1b/E7/E8 完成（0–0.2 GPU·h）**：
  - E1b：per-token ppl 与 ℓ 的 Spearman **+0.863**（保序但丢长度）；IFD 与 ℓ **−0.824**，高 ℓ 状态在 IFD 下秩中位 4/17（反向排除）。
  - E7/E8：33 个 clean 档中 24 个 Q̂≥0.5；整段 P≥0.2 且可修的状态只有 **1/17**（`cf6abd2_1`，L=38, ℓ=1.2），τ=1e−3 时 2/17。
  - E1 逐状态（k=50）：rem 5–502；p≥1e−6 只有 `9a1c4e2_3`（p≈0.4）和 `h1b6e2f_3`（1.3e−4）。
- **G10a′ 完成（2026-12-23 约 17:25，作业 `2051290`，gpuB 3h56m）**：拦截后 login 报错率 **97.8% → 24.7%**（89/91 → 21/85），信息注入达成机制目标；但触发任务成功率 base 7.0% → 候选 **7.0%（0.0pp）**，61/85 登录成功后任务仍失败（stop_reason 全为 completed）；dev_sel 整体 **−2.08pp**（CI [−6.45,+3.09]，0 个 >0.5 退化）→ `harm` 拒绝，retention 未跑。**瓶颈移到登录之后的动作正确性。**
- 按外部 `067866b` 启动 **G10a′**：手机 before-action 的合成观测加入 `phone.login` 的 api_docs 签名（`username`/`password`，明确 username≠phone_number）和凭据指针（`show_account_passwords` 的 phone 项），**不执行任何调用**。三个分区副本已提交；**gpuB `2051290` 于 13:24 拿到卡开跑（h008），L20/A6000 副本已取消**，预计 4h 左右完成。判据：拦截后 login 报错率下降（主）、触发任务成功率上升、安全门 ≥−2pp、retention 净效应在带内。
- **G12（0 GPU）**：42 个可匹配的 credential 报错里，21 个登录前没取过凭据（指针有用），21 个取过但用错（缺 username/字段错/email 当 username）；只做“指针”上限约 50%，应升级为注入值或完整调用示例。
- **G13（0 GPU）**：条件口径下，调用非 login phone API 的 rollout 中，成功侧 3/3 未先 login、失败侧 114/114；成功侧 n=3，phone 认证随任务而变，代码层无法收窄 pattern。
- **G11（0 GPU）**：89 个 login 报错里 schema 类 34（38.2%）、credential 类 51（57.3%）、other 4；schema <60%，只注入 `api_docs` 不够，还需给正确凭据。
- **G7 目标事实（0 GPU）**：175 条成功轨迹里只有 2 条调用过 `apis.phone.login`，且都没先查 `api_docs`；phone 成功多来自环境预认证。以 login 为目标的按类重放只有 2 条数据；若改以“查 api_docs”为目标，成功轨迹有 100/175。
- **G9（0 GPU）**：91 个拦截事件里 **89 个（97.8%）在 3 步内尝试 `apis.phone.login` 但调用报错**（`phone_number` vs `username`、401/422）；1 个登录成功但任务失败；0 个原样重试。意图对、schema 接地错 → 预填（G10）是唯一能修的形式。
- **retention 门裁定**：按外部 `8727359` 删除 `retention_drop` 二级检查；缓存重判 phone 组件 **accepted=true**（v5c，H1 已生成），但按归因记为「门通过、组件无效」，不部署、不进 G4b-2。
- **G4b-1 完成（2026-12-23 01:56，作业 `2046117`，gpuB 4h03m）**：phone before-action 四门。dev_sel **+1.79pp**，CI [−2.56,+6.61]，1 个 >0.5 退化；retention gain 0.0、CI [−4.61,+4.88]、net 0.0、`n_hurt=0`、`n_any_drop=10`。代码以 `retention_drop`（CI 下界 −4.6pp）拒绝，H1 为空；但按外部冻结的“净效应在零假设带内”应通过——门内冲突，未改代码，等裁定。
- **归因**：规则触发率 17.9%（base）/18.3%（候选）；按是否触发拆任务，触发子集 base 5.4% → 候选 4.5%（**−0.9pp**），未触发子集 +1.8pp（噪声）。**组件只拦截、不修复**；可归因效应为 0/负。L20/A6000 副本已取消，当前无作业。
- 按外部 `baf6cf7`/`a9fe8a3` 更正与冻结：
  - 接受三条撤回（“外化稳定正信号”“state-local headroom=0”“学生不按建议行动”），E22 已加更正：2/3 是接地失败、1/3 未照做，n=3；是可靠性问题。
  - 冻结测量口径：四门判据不再改，一次只跑 G4b-1，报告首表固定四项。
  - 验证器修复：`gen_v2_records.py` 改 `n=3`、`q≥0.5`，失败分 `action_errors_immediately`/`runs_but_task_fails`/`verified`；`q_sanity.py` 实测已知修复动作 Q=1.0。
  - 排队：取消 gpuB `2045312`（估计 2027-01-02），改挂 gpu-L20 `2045874` 与 gpu-A6000 `2045974`，两者均 PENDING/Unknown；集群所有 GPU 节点 alloc。G7 未提交。
- 按外部 `0a41630` 执行 G4a′/G4b-1：
  - **G4a′（0 GPU，n=175 成功 + 677 失败）**：phone 成功侧 3/175 = **1.7%**、lift 9.82 → 过门；file_system **10.9%**（19/175）→ 差一点掉出门；其余 5 个 app 仍失败（成功侧 4.6–21.7%）。G4b-1 只带 **phone** 一个候选。
  - **G4b-1 已提交**：`2045312`（gpuB 1×H100，seed 100，dev_sel 84 + retention 40，四门），排队中。
  - **G3″ 代码完成**：`scripts/gen_v2_records.py`（带反馈生成动作 → 1 次续写验证 → 只保留成功动作）、`train_feedback_kl.py --loss ce`。首次 3 条 smoke（`2045316`）**生成 3、验证 0**，耗时约 24 分钟；重跑加 `--debug-out`（`2045628`）确认生成动作确实没有照反馈做（反馈要求先登录，生成仍直接 `search_contacts`；另两条引用不存在的 `login_result`）。
  - **验证器 sanity（`2045870`）**：用 ladder 已修复动作走同一续写路径，**Q=1.0**，说明验证器正常，V2 卡在生成器。按 3 条 24 分钟，139 条串行约 18h（并行 4 路约 5h）。
  - **G4b-1**：phone 一个候选。gpuB 副本因估计 2027-01-02 已取消；现挂 gpu-L20 `2045874`（估计 12-24 12:30）、gpu-A6000 `2045974`、gpuB `2046117` 三个副本，先到先跑、其余取消。集群 5×H100、L20/A6000、3×V100 全部 8/8 卡占用。
  - **0-GPU 先验**：phone 规则在 dev_sel 124 任务 × k=4 的 base rollout 上触发 90/496 = **18.1%** 的 rollout、28 个任务；若修复率 30%，dev_sel 期望约 +5pp，G4b-1 有可测的机会。
  - `ComponentCandidate.meta` 已补；`audit_before_action.py` 每 episode 重置 hook（此前共享 hook 的 `max_fires` 会耗尽并漏计）。

### 2026-12-22（外部 763b9dc：retention 净效应改零假设带；反馈 2×2 样本量确认 17 条）

- 拉取 `763b9dc`（SSH key 被 GitHub 拒绝，改用 https 只读拉取并 fast-forward）。新分析 `ducc_review/analysis_2026-12-22.md` 的核心结论：E22 的 retention `net=-1.5` 落在 40 题 k=4 的零假设带内（`null_net_p95≈3.0`），拒绝理由不成立；门已改为 `net ≥ max(retention_min_net, -null_net_p95)`，并新增 `--extra-seeds`。
- **P-A 已完成**：feedback 2×2 用的是 **17 条 P0-fix 记录**（`runs/b2/s3/feedback_kl_records.jsonl`），不是 `final_round_plan` 要求的 ~136 条，所以“反馈净效应 <+2pp 不投全量”的结论**不能直接套用**。
- 教师-only sweep 分三遍补齐（`2039609`/`2039847`/`2039994`，CPU 队列 `7495-128C-384G`，`MSH_PROXY=""`；登录节点无法直连 Ark，已用 `normal_test` 探针确认计算节点直连可用 1.2 s）：输入 `warmstart_rollout_s100` 的 143 条失败轨迹，`max_tokens` 依次 1200/3000/6000，最终 **139 条**记录（3 条教师仍不返回 JSON、1 条泄漏，不再追）。产物 `runs/b2/s3/feedback_kl_sweep_records.jsonl`、`feedback_sweep_all_texts.json`；`k*` 中位数 6，feedback 中位 231 字符。
- 发现并修复 sweep 的泄漏审计口径：原用整条轨迹做可见上下文，而反馈在第 k 步前展示；改成 `steps[:k]` 后对 139 条补审，**0 条失败**。
- **P-B 已完成，H1 仍为空**：作业 `2039635`（gpuB 1×H100，实际 7h，因 `CAND` 未覆盖默认值而多跑了 `premature_completion` 候选）用修好的 retention 门重跑 dev_sel 84 × k=4 + retention 40 × k=4。目标候选 endpoint（`b2_ext_rec_20261221`，`after=2` 窄触发器）结果：dev_sel **−0.30pp**、CI [−5.75,+5.56]，retention **net −3.25**、`n_hurt=0`、`n_any_drop=21` → `retention_net_negative`。
- **v3 的 +2.98pp 没有复现**：同一候选、同一任务、同一 `--seed 100`，v4 为 −0.30pp；四次同比较 −0.30/+1.49/+2.98/−0.30，均值 +0.97pp、SD≈1.6pp；retention net 从 −1.5 走到 −3.25。`analysis_2026-12-22.md` §6 的“外化方向稳定、+1.39±1.64pp”不成立。
- **retention 门实现 bug**：`net_floor = max(retention_min_net, -null_net)` 在默认 `retention_min_net=0.0` 时退化成 `max(0,-2.75)=0`，零假设校准失效。已改为默认 `None` → floor=`-null_net`；launcher 不再默认传 0。利用 v4 落盘的 1488 条 rollout 缓存重判（`..._v4b.json`，1 分钟、0 GPU），结论仍为 `retention_net_negative`（−3.25 < −2.75）。
- **代码核查与修正**：
  - `--extra-seeds` 原本只重评 dev_sel，没有分析要求的 retention 跨 seed 方差；已补上逐 seed 的 `retention_gain` 及均值/SD/SEM（新增 320 次 rollout/2 seeds）。
  - `null_net_p95` / `null_regression_p95` 的重复次数从“由 rate 推断”改为可显式传入 `repeats`，避免全 0/1 成功率时被推断成 k=1。
  - 协议测试 57 项通过。
- **仪器事实**：v1 与 v3 两次运行都用 `--seed 100`、同一个 H0，但 base rollout 在 124 题中有 **27 题结果不同**，说明当前 vLLM 采样在跨运行上不可复现（连续批处理使 per-request seed 不保证可复现）。因此“换 seed”与“重跑”并无本质区别，跨运行 SD 仍是唯一诚实的方差来源。

### 2026-12-19（4 状态成本校准完成；32 状态 full-ladder 分两片起跑）

- `b2_cost4` 作业 `1984865` COMPLETED，实际耗时 **2h13m54s**（05:11–07:25，gpu-L20 1 卡），约 **33.5 min/状态**。
- 4 状态结果：`82e2fac_1` 选 L3、`h1b6e2f_3` 选 L2、`s6d9a3f_6` 选 L0，均 `repaired`；`22cc237_3` 为 `multi_step`（迭代修复未成功）。`n_repair_errors=0`。
- 全阶梯导出正常：被接受的每一档都写了 `spliced`，且 `verify.replay_success=True`；`22cc237_3` 只有 L4，`82e2fac_1` 有 L3/L4，`h1b6e2f_3` 有 L2/L3/L4，`s6d9a3f_6` 有 L0/L2/L3/L4。之前看到的 `spliced=null` 是未被接受的档位，不是导出失败。
- 教师成本：19 次调用，prompt 51.5k、completion 48.1k、reasoning 44.3k tokens，教师墙钟 389s；教师不是瓶颈，主要成本是学生的 m=4 × n=3 续写与逐档 replay verify。
- 按实测成本，32 状态约 **17.9 GPU·h**，48 状态约 26.8 GPU·h；2 卡并行分别在 9h / 13.5h 左右。选 **32**，不扩 48。
- 正式 S2 full-ladder 已按 16+16 分片提交：`1985283`（gpu-L20，shard a）与 `1985289`（gpu-A6000，shard b），各 8 official + 8 extension，m=4/n=3、`--full-ladder --export-all-levels --verify-all-levels --iterative --max-fix 3`、`continuation_extra=0`。
- 首次提交的 `1985277` 在起跑 41s 后失败：脚本先 `mkdir -p round_000`，而 `create_b2_run` 用 `mkdir(exist_ok=False)` 创建 run 目录，触发 `FileExistsError`。已把 `mkdir` 移到 `create_b2_run` 之后，取消 `1985276` 并重提为 `1985283/1985289`；两片墙钟从 14h 延到 18h（shard b 于 07:37 起跑；shard a 于 08:36 起跑）。
- 新增 `scripts/b2_ladder32.slurm`；同时给 `round_diagnose` 设置 `MSH_REPAIRS_PARTIAL`，每修完一个状态就落盘，避免 14h 墙钟超时丢全部结果。
- 代码审查另修两处：`scripts/probe_repair_nll.py` 的 `rows[221:]` 硬编码改为按 `meta.repair_only` 过滤（并支持 `--task-ids` 指定 4 个 held-out）；新增 `scripts/merge_ladder.py`，合并分片 `repairs.json` 并重建 catalog/profile/cost。
- 14 臂单进程构建在 4 状态 dry-run 中于 L3 后被 SIGKILL（exit 137）；已给 `build_arms.py` 加 `--budget-only` 与 `--target-chars`，正式流程改为先算一次 target，再逐臂构建，固定同一预算。
- S2 κ 可靠性（协议 §4.3）：12 状态（6 official + 6 extension）面板 `runs/b2/kappa12_panel.json`。曾计划用主阶梯做 group A，但复查发现 `7b2d9f1_2` 等任务在主阶梯 fresh rollout 直接通过、没有对应 repair，无法配对；因此改为**两组专门的 12 状态重复**：`1985294`（seed 301，A6000）与 `1989551`（seed 302，L20，已重新提交）。两组覆盖同一 panel，可靠性统计独立于主阶梯。
- shard b 首状态 `2a163ab_3` 已完成：`repaired`，选 L4；L0–L3 均无接受动作，L4 的 `spliced` 与 `replay_success` 为真。首状态含 rollout 共约 35 min，按此外推 16 状态约 9–10h，18h 墙钟足够。
- 至 09:38，a=3/16、b=6/16，全部 repaired；已出现 L1/L2/L4 三种选档（如 `302c169_2`→L1、`60d0b5b_3`/`5e3a9d2_6`→L2），说明 κ 选档不是恒选 L4。
- 至 11:23，a=8/16（6 repaired + 2 multi_step）、b=8/16（7 repaired + 1 multi_step）；目前整体 repaired 13/16，面板修复率足够支撑 SFT。
- 至 11:13，a=7/16、b=8/16；b 出现第一个 `multi_step`（`ce359b5_1`），其余 repaired，选档含 L2/L3/L4。
- 至 11:04，a=7/16、b=7/16；κ 301 首状态 `22cc237_3` 为 `multi_step`、无 replay-clean 档位（不进入 κ 配对），第二状态 `302c169_2` 已出现 L0/L1 接受。
- 至 10:34，a=6/16、b=6/16；两片都在推进，当前慢状态主要是 force/多步分支。
- 至 11:23，a=8/16（6 repaired + 2 multi_step）、b=8/16（7 repaired + 1 multi_step）；目前整体 repaired 13/16，面板修复率足够支撑 SFT。
- 至 11:13，a=7/16、b=8/16；b 出现第一个 `multi_step`（`ce359b5_1`），其余 repaired，选档含 L2/L3/L4。
- 至 11:04，a=7/16、b=7/16；κ 301 首状态 `22cc237_3` 为 `multi_step`、无 replay-clean 档位（不进入 κ 配对），第二状态 `302c169_2` 已出现 L0/L1 接受。
- 至 10:34，a=6/16、b=6/16；两片都在推进，当前慢状态主要是 force/多步分支。
- κ 可靠性 seed 301 作业 `1985294` 已于 09:02 起跑（A6000），12 状态；seed 302 `1989551` 已重新提交到 L20。
- 至 08:58，shard a 完成 **1/16**：`22cc237_3` 为 `repaired`、选 L4（该状态在成本校准中是 multi_step，本次首个候选即达到 q=1）。
- 至 08:48，shard b 已完成 **4/16**，全部 `repaired`：`2a163ab_3`→L4、`302c169_2`→L1、`5e3a9d2_6`→L2、`60d0b5b_2`→L4；说明面板不是只靠 L4，MSH 选档有区分度。shard a 已运行 12 min，尚未产生第一个 partial。
- 待分片完成后：合并两片 `repairs.json`，用 `build_arms.py` 从同一次全阶梯记录切出所有臂；再做 S2 的 κ 重测（12 状态 × 2 组种子）与 S3 主对比。

- S3 训练 `1988140`（gpuB）已 RUNNING：`msh_s100` 训练中（193 条、25 step、约 14s/step）；eval 三作业 `1988160/61/62` 已用 `--dependency=afterok:1988140` 提交，每 job 三 alias（msh/warm/L4）跑 dev_sel_ext k=8。
- L4 对照 cell：seed100 L4 39.35%（高于 MSH 38.89/warm 37.96），seed101 L4 34.95%（低于 MSH 39.12）；方向不一致。seed102 L4 仍在跑。
- 三 seed pooled（按任务平均后场景聚类 bootstrap）：MSH 38.43% vs warm 38.50%，Δ=**-0.08pp**，95% CI [-1.54, +1.62]，p=0.546。预注册主对比未通过 Go/No-Go；按协议不应直接进 S4，需决定扩面板/提高 k，或接受“当前设计测不出效应”的条件结论。L4 对照仍在跑。
- S3 seed102 warm cell 已落盘：MSH 37.27% vs warm 40.05%，Δ=-2.78pp，95% CI [-6.25, +0.46]，p=0.947，7 wins/12 losses。三 seed 点估计 +0.93/+1.62/-2.78，均值约 -0.08pp；主对比目前没有正向证据，等 L4 与三 seed 汇总/加工 seed 方差报告。
- S3 seed101 warm cell 已落盘：MSH 39.12% vs warm 37.50%，Δ=+1.62pp，场景聚类 95% CI [-2.78, +6.02]，p=0.261，15 wins/12 losses。两 seed 点估计同向但 CI 均跨零；仍不能判定有效。
- S3 seed100 的 warm cell 已落盘：MSH 38.89% vs warm_only 37.96%，配对 Δ=+0.93pp，场景聚类 95% CI [-1.85, +4.17]，p_one_sided=0.318；12 wins / 12 losses。**CI 跨零，不能称为有效**；等 seed101/102 与 L4。
- κ 重复 seed301 `1985294` COMPLETED（8h09m）：12 个面板任务中实际失败 8 个（4 个 fresh rollout 通过），4 repaired（302c→L0、7b2d→L3、s6d9a3f→L4、t3e8b5a→L3）+ 4 multi_step。可用 clean 档位仍可比较（含 multi_step 的中间 clean 档）；seed302 `1989551` 仍在跑，完成后用 `kappa_reliability.py` 计算。
- S3 首批 cell（仅 msh alias，尚无 warm/L4 对照）：seed100 msh TGC **38.89%**、seed101 **39.12%**（54 题 k=8，0 infra）；θ0 基线 39.12%。目前看 MSH 单臂没有明显提升，必须等同 seed 的 warm/L4 配对结果，不能下结论。
- 首批评测 `1988206/07/08` 实测只有约 2.5 rollout/min，3 alias×54×8=1296 次会超过 8h 墙钟；已在跑到约 28 条时取消，并把 `b2_s3_eval_pair.slurm` 墙钟改为 12h，保留 `rollouts/` 续跑，重提为 `1988604/05/06`（seed100/101 已 RUNNING，seed102 预计 14:57）。
- 9/9 adapter 已完成：`L4_s102` 于 13:25 保存。评测 `1988206` 已 RUNNING（seed100，三 alias），`1988207/08` 排队（预计 14:57、16:05）；每 job dev_sel_ext 54×k=8。
- `1988197/1988198` 已完成：msh/warm_only 各 3 seed，`msh` train_loss≈0.1435、`warm_only`≈0.1327；截至 13:19 已保存 8/9 adapter，只差 `L4_s102`。评测 `1988206/07/08` 仍等待 `afterok:1988199`。
- 修正后三个训练作业 `1988197/98/99` 已全部 RUNNING；截至 13:11 已保存 `msh_s100/s101`、`warm_only_s100/s101`，`L4_s100` 正在训练，预计 13:30 前完成 9 个 adapter。
- 首次 S3 训练提交 `1988140` 只训练了 `msh_s100` 就结束：`sbatch --export=ALL,...,ARMS=msh,warm_only,L4,SEEDS=100,101,102` 中的逗号被 sbatch 当作变量分隔符，`ARMS` 只收到 `msh`、`SEEDS` 也被截断。训练作业因此提前 COMPLETED，依赖它的评测 `1988160/61/62` 已取消。已删除半成品 adapter，改用三个独立训练作业 `1988197/98/99`（每个只传 `ARMS=msh|warm_only|L4`，`SEEDS` 用脚本默认的 100/101/102）重跑。
- 代码审查另补一处：`build_arms --repair-share --equal-budget` 在 `--arms` 不含 `warm_only` 时原先会静默退化为 unbudgeted；已改为显式报错，要求传 `--target-chars` 或把 `warm_only` 放进 arms。协议测试 35 项通过。
- P0-2 NLL 已完成（`1994719`，1m07s）：17 个 repaired 状态的 a* token NLL 均值 θ0 0.7608、warm 0.7650、msh **0.6662**、L4 0.6780。msh−warm=−0.0988，族聚类 95% CI [−0.1569,−0.0589]，17/17 个状态下降；L4−warm=−0.0870。说明修复数据确实把 a* 的动作概率学进去了，但 S3 任务成功率没变——需 P0-1 面板评测判断瓶颈在 a* 之后。
- P0-3 首批贪心 cell：msh_s100 与 warm_s100 都是 **18.75%**（32 面板、k=1、temperature=0），没有差异；theta0/L4 仍在跑。P0-4 完成：33 个 clean 档中 θ0 总 NLL≤25 的仅 6 个，p_emit≥0.2 的仅 1 个，逐档表 `runs/b2/s3/per_level_ell_table.json`。
- P0′ 完成（normal_test，4096 上下文；原 12k 在 V100 注意力 OOM，已改为 `logits_to_keep` 只保留目标后缀）：C 标记不降 NLL（+7.8，3/17 下降）；B help 对 a_fail NLL 平均 +25.4（0/7 下降）；D a* 比 a_fail 低 446 nats（16/17）。结论：标记/反馈两条不成立，a* 比失败动作更接近学生分布，但 token 重合 86%，DPO 价值需外部判断。产物 `runs/b2/s3/p0prime_forward_theta0.json`。
- 外化 `component_accept` 最终结果：两个候选都 regression 拒绝（premature −0.89pp，CI [−3.33,+1.49]，13 regressions；endpoint 0.0，CI [−2.68,+2.38]，14 regressions），`n_accepted=0`，H1 为空；dev_sel 84×k4、0 infra。
- P1′ lr 扫描 4 个 job（3e-6/1e-5/3e-5/1e-4）已提交；另提交 `2010805`（dependency afterok）在 17 个 a* 状态上测各 lr 的 NLL/greedy-match，输出 `runs/b2/s3/lr_scan/action_metrics.json`。
- P1′ lr 扫描完成（action-only，8 passes）：a* mean NLL/token θ0 0.9667 → 3e-6 0.9124 → 1e-5 0.8708 → 3e-5 0.7828 → 1e-4 0.7011；argmax 83.4%→86.1%；但 `p_emit≥0.2` 仍全为 0。动作级指标单调改善，任务成功率未测。
- 外化 acceptance 最终 `n_accepted=0`：premature −0.89pp（13 regressions）、endpoint 0.0（14 regressions），H1 为空。
- 机制门 `2012420` 完成（22 个面板失败状态，k=4）：premature 候选 +2.27pp，CI [−3.26,+7.14]，2 regressions（null≈2.4）；endpoint 候选 −3.41pp，CI [−10.23,+3.26]，6 regressions。均因 CI/regression 被拒，H1 为空；机制门显示 premature 点估计为正但不显著。
- 发现并修复外化 acceptance 的**缓存碰撞**：`component_accept` 给候选 harness 保留 base id（H0），`RolloutBackend` 按 harness_id 复用 rollout 目录，导致候选直接重载 base 轨迹、gain 恒为 0；首次审计因此错误地“accepted 2”。已给候选 harness 唯一 id `H0__<candidate>`，取消旧 safety gate，重跑 `2013779`（22 状态审计）与 `2013780`（dev_sel 84 审计），并保存 rollout 以计算 RecoveryHook 触发率。
- 修正 harness 缓存碰撞后，机制审计门 `2013779` 完成：两个候选在 22 状态上 gain **+2.27pp**，CI [−3.41,+7.61] / [−3.57,+7.61]，4 improvements / 2 regressions；RecoveryHook 触发计数为每个 22-task seed 14–32 次（fired 同量级），说明组件确实触发。因 `max_regression_rate` 默认 0.05（22 题允许 1 个）仍被拒，但这不是“从未触发”的空结果。
- 安全门 `2013780` 完成：**endpoint 候选被接受**（gain +1.49pp，CI [−1.79,+5.67]，0 个 >0.5 退化，触发 52–70 次/84×4 seed）；premature 候选被 `harm_ci` 拒绝（+0.60pp，CI [−2.67,+3.89]，1 regression）。H1 含 endpoint 组件，已提交 `2017029` 在 32 面板上评 H0/H1（k=4）。
- H1 的 32 面板 H0/H1（k=4）完成：H0 18.75%、H1（endpoint prompt_rule）**13.28%**；H0−H1 = +5.47pp，CI [−1.67,+12.5]，H1 触发 21–33 次/32-task seed。即安全门接受的组件在面板上点估计 **有害**，触发率很高；这是外化门与机制门不一致的新证据。
- 重新合成窄候选后再次审计：premature pattern `successful|Execution` 仍在成功观测命中 42.2%、lift 1.18；endpoint 的精确 pattern 成功命中 3.9%、lift 1.50，仍未过 `success≤10% / lift≥2`。两候选都被触发器审计拒绝，没有进入四门/GPU 接受。按外部 P3，下一步需要结构化触发或更窄的失败签名匹配；未擅自放宽门。
- 修正 P0′ 数据错误：原始失败轨迹未带 `msh_k_star`，`make_repair_only` 实际监督整条轨迹；重建后仅监督失败动作。重算：C 标记 +7.79 NLL（3/17 改善）；B help +34.57（0/7）；**B feedback 文本 +33.42（1/17）**，即反馈在 16/17 状态强烈抑制失败动作；D a* 比 a_fail 低 177 nats（14/17）。这支持 HinT-SD 式反馈蒸馏。
- 触发器特异性审计（零 GPU，`audit_trigger`）完成：premature pattern 在成功观测命中 11.9%、lift 0.84；endpoint 命中 3.9%、lift 1.50；两者都未过 `success≤10% / lift≥2`，直接从 H1 候选中排除。这解释了 H1 在面板上的负效应。已把 synthesizer 提示改为要求 trigger-specific，并开始重新生成窄候选（normal_test `2020650`）。
- recurrence endpoint 四门结果：触发器审计 after=2 过门（success 0.56%、lift 2.25），机制门 `2022299` accepted（+2.27pp，CI [0,+5.95]，0 regressions）；但安全门 `2022300` **harm_ci 拒绝**（dev_sel gain −0.30pp，CI [−5.36,+4.46]，0 个 >0.5 退化，10 improvements）。retention 门因 safety 失败未运行；H1 为空。
- recurrence 触发审计：premature 在 after=1/2/3 仍不特异；endpoint 在 after=2 成功命中 0.56%、lift 2.25（过门），after=3 lift∞。已用 `--trigger-after 2` 重合成 endpoint 候选；四门 `2022299`（机制 22）与 `2022300`（dev_sel84 + retention40，`retention-max-hurt=0`）已提交 gpuB。
- recurrence endpoint 候选的机制门 `2022299` 完成：**accepted**，22 状态 +2.27pp，CI [0,+5.95]，2 improvements、0 regressions；这是外化候选第一次过机制门。dev_sel+retention 门 `2022300` 仍在跑。
- feedback KL 面板结果（32 题×k=8）：feedback 16.02%、warm 19.14%、theta0 14.84%；feedback−warm = **−3.12pp**，CI [−9.56,+2.42]，p=0.879；feedback−theta0 +1.17pp，CI [−4.03,+5.47]。HinT-SD 在 17 条数据/1 seed 上没有任务成功率优势。
- feedback KL 训练完成（`2026017`，15 epochs，loss 0.5447→0.4830，q/v 5.9M 参数）；已提交 32 面板 k=8 评测 `2026142`（warm/feedback/theta0 三 alias）；safety-mode endpoint gate `2025673` 仍在跑。
- 修正 P0′ 失败轨迹的 k* 缺失后，B 诊断重算：help 对 7 个状态的 a_fail NLL +34.57（0/7 下降），17 状态的生成反馈 +33.42（1/17 下降）——反馈强烈抑制失败动作，HinT-SD 信号成立（16/17）。已实现 `train_feedback_kl.py`（token-level reverse KL，q/v，lr3e-6，15 epochs），作业 `2026017` 已提交 gpuB；同时 safety-mode endpoint gate `2025673` 运行中。
- safety-mode endpoint 四门：dev_sel **安全门通过**（−0.30pp，CI [−3.74,+3.09]，0 个 >0.5 退化）；retention 40 题 **retention_hurt_count 拒绝**：n_hurt=13（含任意单次翻转），其中仅 1 个 >0.5 退化；net +0.5，gain +1.25pp，CI [−5.36,+7.93]。H1 为空。这是首次走到第四门，暴露 retention 计数门把 k=4 噪声当退化。
- feedback+rehearsal 2×2 面板：theta0 14.84、warm 18.36、feedback 17.19、feedback+warm 18.75（32×k8）。feedback−warm −1.17pp（CI [−5.83,+3.31]），feedback+warm−warm +0.39pp（CI [−3.93,+5.08]），feedback+warm−feedback +1.56pp；合计净效应 <+2pp，按外部决策规则不应启动 90 GPU·h 全量。
- retention 门重跑 `2030061` 因 `component_accept.py` 未导入 `null_regression_p95` 在 2h 后 NameError；已修 import，重跑 `2033174`。
- P0 仪器标定完成（`2030051`）：同一 θ0、32 面板、k=1、3 个 rollout seed 的 TGC 15.62/12.50/21.88，mean 16.67、SD **4.77pp**、range 9.38pp；即当前 1-seed 面板的 resolution 远大于 1–2pp 效应，后续必须报告 MDE/seed SD。
- 已 pull `7aae2b7`（final_round_plan）与 `3349e01`（ℓ prefilter、feedback_sweep、eval groups/MDE）；本地仪器标定 commit 已 rebase。外部计划：先做 R1–R10 彩排（约 5 GPU·h），冻结口径后再跑约 90 GPU·h 全量；决策规则：反馈净效应 <+2pp 或为负则不跑 90 GPU·h 全量。
- feedback KL 32 面板（k=8）：feedback 16.02 vs warm 19.14（−3.12pp，CI [−9.56,+2.42]），但外部指出这是 feedback 与 rehearsal 的混合对比；feedback−θ0=+1.17pp。已启动三项修正：P0 同 θ0 三 rollout seed 仪器标定 `2030051`；P2 修正 retention 门重跑 `2030061`；P1 从 warm_only adapter 出发的 feedback+rehearsal 臂 `2030062`（近似 2×2）。
- retention v3（修 `null_regression_p95` import 后）完成：dev_sel 安全门 **+2.98pp，CI [0.69,5.28]，p=0.007，16 improvements/0 regressions**；第一次出现显著正向 dev 信号。retention 40：n_hurt=0（>0.5 幅度）、n_any_drop=13、net **−1.5**、hurt_budget=2 → `retention_net_negative` 拒绝；H1 为空。
### 2026-12-20（外部 4f3b5dc：修外化噪声门，重跑外化 gate）

- 已 pull `4f3b5dc`：`component_eval` 增加 noise-floor/null_regressions，`component_accept` 增加 `--min-regression-delta` 和 `--harm-tolerance`；协议测试 45 passed。
- 按外部判断，之前外化被拒是 k=4 的“任何下降”噪声门，不是组件有害；已记录 `null_regressions`。
- 在 `agent.py` 把 RecoveryHook 的 `counts/fired` 写回 `traj.meta`，以后可以报告外化组件触发率（之前无法解释 0.0pp）。
- 重跑两个 gate：`2012420`（22 个面板失败状态，k=4，机制门，min_delta=0，harm_tolerance=0.02）和 `2012421`（dev_sel 84，k=4，安全门，min_delta=0.5，harm_tolerance=0.02）；gpuB 排队中。未做 P3/反馈蒸馏。

### 2026-12-20（P0′/外化结果；P1′ lr 扫描起跑）

- P0′ 完成：`<RETHINK>` 标记 mean NLL 273.2→280.9（3/17 下降），help 反馈 a_fail NLL 平均 +25.4（0/7 下降），a* 比 a_fail 平均低 446 nats（16/17）。标记/反馈两条不成立；D 的 DPO 信号需外部判断。
- 外化：粗类 catalog 5 个 ≥3 簇，修正 `Externalizer.propose` 在 L4 无 help_text 时返回空候选；teacher 生成 2 个候选，`component_accept` 84×k4 结果：两个都 **regression 拒绝**（premature −0.89pp，CI [−3.33,+1.49]，13 regressions；endpoint 0.0，14 regressions），`n_accepted=0`，H1 为空。外化首轮没有产生可接受组件。
- 按外部 22cdf32 的 P1′ 开始 lr 扫描：用 action-only msh 数据（17 条 repair code-only + 175 warmstart，193 records），lr={3e-6,1e-5,3e-5,1e-4}、8 passes、seed100；作业 `2010706/07/08/17` 已提交 gpuB，排队中。
- 未做 S4/扩面板。

### 2026-12-20（外部 22cdf32：action-only + 文献配方；P0′/外化启动）

- 已 pull 外部 `22cdf32`：新增 `--action-only`（只监督代码块）、`raw_training_recipes.md`、`msh/taxonomy.py`/`preference.py` 等；协议测试 43 passed。外部修正了实验优先级：P0′ 纯前向诊断 → P1′ lr/视图扫描 → P2 外化；不再跑整段 thought+a* SFT，不做单轮小样本 DPO。
- 用 `scripts/recluster_taxonomy.py` 生成粗类 catalog：`premature_completion` 3、`wrong_endpoint_or_param` 3、`auth_or_token` 4、`incomplete_aggregation` 4、`wrong_output_format` 3 等；路由前两个到 externalize。
- 外化解化器原先在 L4 簇没有 help_text 时直接返回空候选；已修为允许 teacher synthesizer 用 failure signature 生成候选。重跑探针 `2007566`（normal_test）得到 2 个候选：`ext-premature_completion-prompt_rule-r0` 与 `ext-wrong_endpoint_or_param-prompt_rule-r0`，均 audit_ok。
- 已提交 `2007572`（gpuB）跑 `component_accept`：dev_sel 84 × k=4，theta0，base vs 两个候选，max-regression 0.10，输出 H1；排队中。
- P0′ 三组前向数据已构造：a*、a*+`<RETHINK>`、a_fail、a_fail+help；`2007546`（gpuB）排队，预计 14:48 后起跑。未做 P1′ lr 扫描/S4。

### 2026-12-20（外部 80a0dce/af31543：按 ℓ 分流；P1 外化探针已提交）

- 已 pull 外部两个提交：新增 `msh/taxonomy.py` 粗类、`msh/preference.py` diff/edit-only、`SFTDataset` spans 支持、`profile.state_routes` 的 sequence-level κ 与外化带；协议测试 43 passed。
- 用 `scripts/recluster_taxonomy.py` 把现有 22 个失败按粗类重聚类：`premature_completion` 3、`wrong_endpoint_or_param` 3、`auth_or_token` 4、`incomplete_aggregation` 4、`wrong_output_format` 3，其余小簇；无需重跑阶梯。
- 新建 `runs/full/b2_ext_20261220`：coarse catalog + routing，只把 `premature_completion` 与 `wrong_endpoint_or_param` 路由 externalize；`round_harness_probe --use-synthesizer` 作业 `2007474`（gpu-L20）已提交，等 teacher 生成候选组件。
- P0-3/P0-4 结果已记录：贪心 17 受训状态 MSH 5.88 vs warm 17.65；33 个 clean 档仅 6 个 θ0 总 NLL≤25、1 个 p_emit≥0.2。未做 P2/P4。

### 2026-12-20（P0-3/P0-4 完成：贪心也未见 MSH 增益，逐档 ell 极低）

- P0-3 贪心面板（temperature=0，k=1）：32 面板 θ0 15.62、warm 18.75、MSH 18.75、L4 15.62；**17 个受训状态 MSH 5.88 vs warm 17.65（−11.76pp，CI [−29.41,0]，0 wins/2 losses）**；15 个无修复状态 MSH 33.33 vs warm 20，但与修复数据无关。
- P0-4 逐档 θ0 ell：33 个 replay-clean 档中仅 6 个总 NLL≤25、仅 1 个训练后 p_emit≥0.2；8 个 L4 状态的 θ0 总 NLL 314–812，且没有更低 κ 的 clean 档可替换（`lower_or_equal_05` 为空）。逐档表 `runs/b2/s3/per_level_ell_table.json`，Q/κ/k* 回填 `runs/b2/s3/p0_answers.json`。
- 这说明“温度 1.0 采样抹掉动作”的解释也不充分；贪心同样不支持 MSH 增益。按用户要求不启动 P1/S4，等外部模型基于 P0-3/P0-4 判断下一步。

### 2026-12-20（按外部 fbe80d9 执行 P0-3/P0-4）

- 已 pull 外部提交 `fbe80d9`（序列级 κ 门、`--view`、`p_emit`/greedy-match、P0-3/P0-4 计划），协议测试 38 项通过。
- 已按诊断修正 P0 的记账错误：受训 17 状态上 MSH−warm = **−2.21pp**；15 个无修复数据状态 +6.67pp；32 面板 +1.95pp 是两者的加权，不能解读为泛化增益。warm_only 在 17 状态上比 θ0 +5.9pp，MSH 修复数据反而拉低。
- 已确认序列级 κ 门：17 条中 8 条 L4 动作的 κ_total=292–810、a* 长度 207–553 token，temperature 1.0 下几乎不可发出；这是“动作 NLL 降但任务成功率不升”的机制解释。
- 已提交 P0-3 贪心面板（`1997204/1997205`，32 面板 × k=1、`MSH_VLLM_TEMPERATURE=0`，msh/warm 与 theta0/L4 两 job）和 P0-4 逐档 ell probe（`1997229`，33 个 clean 档，θ0 adapter，`--greedy-match`）。
- 未启动 P1/扩面板/S4；等 P0-3/P0-4 结果和外部指示。

### 2026-12-20（P0 完成：a* NLL 下降，但失败状态任务完成率未提高）

- P0-1 面板 4 个 cell 完成，0 infra error。32 面板 TGC：θ0 16.41、warm 17.19、MSH 19.14、L4 19.53。
- 22 个实际失败状态：θ0 8.52、warm 11.36、MSH 10.80、L4 11.36；主对比 MSH−warm **−0.57pp**，95% CI [−5.43,+3.65]（MSH 反而略低）。
- 10 个修复时通过状态：MSH/L4 37.50 vs warm 30.00、θ0 33.75；MSH−warm +7.5pp，CI [−5.0,+21.25]（未见明显遗忘，但样本只有 10）。
- P0-2 NLL：MSH 0.6662 vs warm 0.7650，Δ=−0.0988，CI [−0.157,−0.059]，17/17 状态下降。
- 结论：a* 被学进去了，但失败状态的任务成功率没有提高；瓶颈在 a* 之后的续写/任务完成，或剂量仍不足。按外部决策树属于“面板≈、NLL↓”分支；**不做 P1/扩面板/S4 决策，等外部模型指示**。
- 全部 P0 作业已结束，当前队列为空。

### 2026-12-19（按外部模型 009bb9f 指示开始 P0 诊断）

- 已 `git pull` 外部提交 `009bb9f`；它新增 `ducc_review/analysis_2026-12-19.md`、`allocate_budget()` / `--repair-share`、eval 的 `TASK_IDS_FILE/SPLIT` 开关，并新增 4 个测试（本地 35 项通过）。
- 诊断结论：S3 空结果主要是剂量（修复信号约 0.9%）、指标错位（dev_sel_ext 与 train 零族重叠）和功效（MDE≈3.6pp）叠加，不应扩面板/进 S4/改写条件结论。
- 已按指示提交 P0：
  - panel manifests `b2_panel32` / `b2_panel22_fail` / `b2_panel10_pass`；
  - `1994720`（msh_s100 + warm_s100）与 `1994721`（theta0 + L4_s100）在 32 面板任务 × k=8 上评测；
  - `1994719` 跑 17 条 repair-only 的 a* NLL probe（θ0/warm/msh/L4）。
- 三个 P0 作业当前 PENDING（gpuB），预计 21:56/22:26 起跑；未执行 P1 剂量扫描，等 P0 结果按决策树决定。
- `--repair-share` 已在 17 条 merged repairs 上做 dry-run：share 0.25 实际 0.258，repair_rows 238、base_records 135、总 913595，代码可用。

### 2026-12-19（κ 可靠性完成：sign 0.8、Pearson 0.896，但只有 4 个共同状态）

- κ 重复 seed302 `1989551` COMPLETED（6h02m）：12 面板任务中 11 个失败，7 repaired + 4 multi_step。
- `kappa_reliability.py` 对比 seed301 vs seed302：**4 个共同状态、8 个 (task,level) 测量**；Pearson **0.896**、Spearman **0.881**、相邻档符号一致率 **0.8**（5 个 pair，超过协议 0.7 门槛）、argmin 选档一致率 **1/3**。
- 注意：共同状态只有 4 个（部分面板任务 fresh rollout 直接通过，或只在一组中修复），可靠性结论的样本量很小；argmin 一致性低，说明“选哪一档”仍不稳定。完整 JSON：`runs/b2/kappa_reliability_301_302.json`。
- 全部实验作业已结束，当前队列为空；没有新增实验。

### 2026-12-19（S3 主实验完成：无 MSH 正效应，主对比未过 Go/No-Go）

- 9 个 cell（3 训练 seed × msh/warm/L4）全部完成，0 infra error。
- 逐 seed TGC：seed100 38.89/37.96/39.35；seed101 39.12/37.50/34.95；seed102 37.27/40.05/38.89（MSH/warm/L4）。
- 三 seed pooled：**MSH−warm = −0.08pp，95% CI [−1.54,+1.62]，p=0.553**；L4−warm = −0.77pp，CI [−2.62,+0.62]，p=0.804。主对比未通过 Go/No-Go。
- 结论：17 条修复数据、22 个实际失败、当前配方下，未检测到 MSH 相对 warm-only 的正效应；不能据此宣称 MSH 无效。按协议不进入 S4。
- 完整记录见 `document/experiment_results.md` E13；聚合文件 `runs/b2/s3/aggregate_msh_warm.json`、`aggregate_L4_warm.json`。
- 用户要求：不再擅自决定扩面板/进入 S4；等全部闭环（含 κ 重复）结束后同步 GitHub，交外部模型分析判断。

### 2026-12-19（14 个臂完成；S3 主三臂训练已提交）

- 合并后 arm 构建：`msh` 17 状态、L0=2、L1=2、L2=7、L3=5、L4=17、random=17（`seed=20261219`，默认 seed 下某条 export 导致进程被 SIGKILL）、dependence/rarity/level/kappa_shuffled/unweighted/keep_help 均 17。
- 等预算 target=915289；`pad_to_budget` 以整条 warm-start 记录补齐，因此实际 supervised chars 为 915289–923360（约 +0.9% 的粒度误差），不是严格逐字符相等；报告时需注明。
- `msh` 的档位分布：L0=2、L1=1、L2=5、L3=1、L4=8；说明 κ 选档确实覆盖低档，并非全部落到教师动作。
- S3 主三臂训练作业 `1988140`（gpuB）已提交：`msh / warm_only / L4` 各 seed 100/101/102，共 9 个 adapter；从 θ0 继续 LoRA-SFT，lr=5e-5、1 epoch、max_length=12288。

### 2026-12-19（S2 两片完成：22 个实际失败、17 repaired、5 multi_step；开始切臂）

- shard a `1985283` COMPLETED，4h17m；12 个失败（4 个面板任务 fresh rollout 直接通过），9 repaired + 3 multi_step。
- 合并 `a+b`：**22 个实际失败 / 17 repaired / 5 multi_step**；选档 L0=7、L1=1、L2=5、L3=1、L4=8。教师 101 次调用，无 repair error。产物 `runs/full/b2_ladder32_merged/round_000/`。
- 审查发现 `msh/arms.py` 未过滤 `status != repaired`，会让 multi_step 的中间档进入臂数据，与 `sft_data.select_clean_repairs` 不一致；已修并验证 4 状态 dry-run 从 4 条降到 3 条，正式 17 条 repaired 不受影响。
- 等预算 target 实测 **915289** 字符；正在用 `--target-chars 915289` 逐臂构建 14 个数据集（后台，3 并行）。
- S3 计划：主三臂 `msh / warm_only / L4` 各 3 个训练种子；dev_sel_ext 54 题 k=8；同一次 full-ladder 切臂。

### 2026-12-19（S2 shard b 完成：10 个失败、8 repaired、2 multi_step）

- `1985289` COMPLETED，耗时 **4h56m**（07:37–12:33，A6000）。
- 该片 16 个面板任务中，**6 个在本次 fresh rollout 直接通过**（`7b2d9f1_6, 7d7fbf6_3, aa8502b_2, f6d9b4e_4, h1b6e2f_5, t3e8b5a_4`），因此实际失败 10 个；8 repaired、2 multi_step（`ce359b5_1`、`p3c6e9a_4`）。`n_repair_errors=0`。
- 修复档位覆盖 L1/L2/L3/L4（如 `302c169_2`→L1、`5e3a9d2_6`/`f8c2e5b_6`→L2/L3/L4、`2a163ab_3`/`60d0b5b_2`/`692c77d_1`/`s6d9a3f_5`→L4）。
- 教师 44 次调用：prompt 128.4k / completion 112.9k / reasoning 98.9k tokens，1071s；无错误。
- 需要注意：稳定失败集（3 seed ≥2/3）并不等于每次 fresh rollout 都失败；正式 S2 的失败率应按本次实际失败数报告，不能把 6 个通过项算成修复失败。

### 2026-12-19（θ0/失败集完成；S2 4 状态成本校准排队）

- θ0 在 dev_sel_ext 54 条上 k=8 完整评测：54/54、infra_errors=0、TGC **39.12%**；高于协议 15–35% 目标，对内配对仍有效，对外绝对数需注明偏差。
- 3-seed train rollout：174×3=522，infra_errors=0，TGC **28.35%**；稳定失败（≥2/3）**124 条**。
- 面板：官方与扩展失败分布极不均衡，`select_panel` 原始只选 4 个官方；改为 **16 official + 16 extension = 32** 的面板 `runs/b2/stage2_panel32.json`。
- 4 状态 full-ladder 成本校准作业 `1984865` 已完成（结果见上一条）；配置 m=4/n=3、full_ladder、export/verify_all_levels、continuation_extra=0、iterative max_fix=3。
- 修复 AppWorld worker 的 transformers/freezegun 冲突：context budget 不再在 worker 内导入 transformers，43 条 `NameError torch` 轨迹已重跑消除。

### 2026-12-18（按正式协议完成 5-seed warm-start；θ0 基线排队）

- 按协议 S1，base Qwen3-4B 在 B2 train 174 条上跑 5 个 rollout seed（100–104）。
- 成功轨迹：30 + 40 + 31 + 34 + 40 = **175 条**，超过协议 ≥120 的目标；合并为 `data/sft/b2_warmstart_3seed.jsonl`。
- 单独 SFT（避免 vLLM 子进程占卡）3 epoch，loss 0.143；adapter：`runs/b2/warmstart_adapter_3seed`。
- Stage 1 下一步：θ0 在 dev_sel_ext 54 条上 k=8 基线，作业 `1982891`（gpuB）已提交。
- 之后按协议做 3-seed train 失败面板、4 状态成本校准、32 状态 full-ladder、arms 与主对比。

### 2026-12-18（B2 模型侧闭环首次有效 Stage A/B；按用户要求暂停，先定完整协议）

- 修复 `DATA_ROOT` 跟随 `APPWORLD_ROOT`；自定义任务 `compiled_solution.py` 为空时回退 `solution.py`；修后扩展任务参考解可用。
- 修复正式 SFT 的 clean/replay 过滤：本轮 12 条 repaired 全部 `verify.replay_success=True`；只有 3 条落入 internalize 簇（`missing_search_query`、`unauthorized_no_access_token`、`wrong_file_categorization`）进入 SFT。
- Stage A：174 条 train rollout，总失败 136；固定 24 个失败面板；12 repaired、10 multi_step、2 no_candidates；教师 44 次调用。
- Stage B：38 条 warm-start + 3 条修复 = 41 条，训练 loss 0.126，θ1 adapter 已生成。
- Stage C 启动后按用户要求取消，未产生有效 θ0/θ1 对比结果；不能报告 MSH 效果。
- 当前问题：24 面板只产生 3 条 internalize 修复，样本过少；B2 尚未接 externalization/teaching，也没有 2×2 H1；B 线结构性多样性/边界 decoy 仍未补。
- 用户决定：停止逐步试错，先与 external reviewer 定完整实验设计、整体链路和全量协议，再一次性开启正式实验。

### 2026-12-18（B2 正式 warm-start 完成；全量闭环已提交）

- 在 `root_msh` + `splits_manifest_b2.json` 上完成 B2 warm-start：train 174 条（官方 90 + 扩展 84）。
- base Qwen3-4B rollout：处理 170/174，TGC 21.8%、tgc_loaded 22.5%，导出 38 条成功轨迹。
- 3 epoch LoRA SFT 完成，loss 0.137，adapter：`project/msh/runs/b2/warmstart_adapter`。
- 修复 rollout worker 污染：`max_tasks_per_child=1`；SFT 前硬停 vLLM，解决同卡 OOM。
- 已提交全量闭环作业 `1979579`（gpuB）：174 train 诊断/修复 → SFT → 63 dev_val → 84 dev_sel θ0/θ1 2×2；因 GPU 队列预计凌晨起跑。

### 2026-12-17（GPT 审查修复；B 线扩到 30 族 × 6 条 = 180）

- 逐条核对 `document/GPT-advice/analysis_2026-12-17.md`：H1、H2、H4、H5、M1、M11、M13、M14 属实并修复；H3（L4 audit_ok）是方法定义的高档帮助，不是 prompt 泄漏，保留并说明；κ 按 token 归一化与方法文档一致，列为 RQ1 消融而不是代码 bug。
- A 线代码：路由用簇 ID（catalog evidence 映射）；续写 worker 传模型 alias；Q 分母计入超时/崩溃；harness 绑定到 train backend；replay 应用同一个 obs hook；SFT 标签补 `<|im_end|>` 并避免 few-shot 误匹配；教师 meter 改为每条 repair 的增量；pipeline 增加可选 dev_sel 配对接受钩子。新增回归测试，`pytest` 84 passed / 4 skipped。
- B 线修复：s7 group 检查先取 Payment 变更；e2/f5 末尾换行容忍；5e 排序/分隔符写明；s6 四舍五入写明；t1/t2 改为专用项目；t3 只点名两个新建项目；所有受影响任务重新生成。
- B 线扩量：全部 30 族统一为 6 条，共 180 条；GPT 第二轮审查后重划角色为 train 84 / dev 90 / eval 6（14/15/1 族）。路径、标签、marker、标题等参数随机化后，指令唯一率 167/180 = 92.8%，初始状态哈希 180/180 唯一；新增 `scripts/audit_b2_diversity.py`、实例级 no-op 审计（180/180 拒绝）与 `b2_snapshot.json` / 暴露台账。
- 参考解 180/180、split/generator/语义/参考解 API/多样性审计均 `errors=[]`；5 对高 API 重叠中 4 对同 split，4c/9a 为显式 transfer。
- 已提交并推送到 GitHub `main`，commit `72fab27`（GPT 审查修复与 180 条数据）。
- 文档：新增 `document/gpt_advice_response_20261217.md`；`appworld_ext.md`、`README.md` 更新到 180 条。30 族各 1 条校准完成：学生 12/30 = 40.0%（easy 3/6、medium 6/16、hard 3/8），教师 30/30；7b 首次失败为末尾换行误拒，修复后重跑成功。1 条/族无法区分 medium/hard。

### 2026-12-17（扩展数据第四批 10 族完成，20→30）

- 新增最后 10 族，当前 **30 族 / 102 条**：`f5c8a3d` CSV 分 region + 汇总、`f6d9b4e` manifest 重命名、`s8e1f6a` Splitwise 支出更正、`q2b7e4c` Spotify 歌手清理、`v2f7a2d` Venmo 条件批准、`s9c2f7d` Splitwise 复合键去重、`t3e8b5a` Todoist 跨项目逾期、`t4f9c6b` Todoist 标签评论、`p6b3d8f` 手机标签闹钟删除、`t5a2c7e` Todoist 标签完成。
- 难度分布：easy 6 族/24 条、medium 16 族/54 条、hard 8 族/24 条；split 为 train 8 族/30 条、dev 11 族/36 条、eval 11 族/36 条。
- GPT 审查后重划角色：train 14 族/84 条（12/48/24，覆盖 7 个应用、含 7b/h1 跨应用），dev 15 族/90 条（6 dev_val + 9 dev_sel），eval 仅 4c transfer 6 条。
- 最后 10 族均 3 条实例，参考解、no-op、5 个负例、1 个合法替代解通过；p6 初版只有 4 个负例，补 `relabel_decoy` 后达到 5 个并重跑通过。
- 30 族全量审计：`validation_passed=102/102`，split/generator/语义/参考解 API 均 `errors=[]`；语义审计仅保留 4c 的显式 transfer warning。
- 淘汰记录：p5 闹钟时刻平移、f7 文件压缩、q3 Spotify liked 清理均因 setup/verifier 不稳定移除，未进入统计。
- 最后 10 族校准完成：学生 4/10（s8/t4/t5/v2 成功；easy 1/2、medium 3/6、hard 0/2），教师 10/10。累计 30 族学生 13/48 = 27.1%、教师 28/30 = 93.3%。
- 教师 smoke 发现 f5 的 verifier 会误拒“region CSV 末尾带换行”的合法解；改为 `rstrip("\n")` 比较并重生成 3 条，参考解、5 个负例、带末尾换行的替代解全部重跑通过；教师重跑 f5 成功（11 步）。同类问题排查后放宽 e2 的 index 末尾换行比较，负例/替代解重跑通过。
- f6 教师首轮是 429 限流而非任务失败；calibrate 脚本把 429 重试从 5 次扩到 8 次，重跑 f6 成功（11 步）。
- 文档已更新到 30 族/102 条：`document/appworld_ext.md`、根 `README.md`；最后 10 个 generator 已复制到 `extension/appworld-dev/custom_generators/`。
- 产物：`manifests/{b2_task_manifest,b2_split_manifest,family_metadata,semantic_family_audit,reference_solution_audit,custom_generator_audit}.json`、`logs/ext30_*`。
- 已提交并推送到 GitHub `main`，commit `6ce9e98`（30 族最终提交，远端 head 已核对）。

### 2026-12-17（项目快照上传 GitHub）

- 新建根 `README.md` 和 `.gitignore`，只上传代码、文档、配置和小型审计清单；不上传模型、数据、envs、runs、adapter、PDF、`.env` 和 `.ssh`。
- GitHub SSH 新密钥为项目内 `.ssh/msh_github_ed25519`（ed25519，已 gitignore）；旧 2048-bit RSA 不再使用。
- 已推送到 `git@github.com:YUEcjy13/MSH.git`，分支 `main`，commit `d544a11`，共 218 个 tracked files，约 2.1M。
- B 线上游 repo 不整包上传；自定义 generator 复制到 `extension/appworld-dev/custom_generators/` 供远端审阅。
- 远端仓库用于另一台开发机上的模型审阅代码和实验设计，不包含可运行数据/权重。

### 2026-12-17（低风险清理 A）

- 用户确认只清理低风险 A 层；未动 `runs/full`、`runs/sft`、`data/full`、`dataset/appworld`、模型、envs、官方参考数据和 invalid 证据。
- 已清理：`envs/cache/pip`（约 4.3G）、B 线 `*_smallscale_20261216_180556` 三个目录（约 15M）、`project/msh/.pytest_cache`、`project/msh` 下 `__pycache__`。
- 已清理 `tmp/`（约 911M）和 `extension/appworld-dev/root/experiments/outputs`（约 93K）；清理时旧作业已取消、新作业 `1977241` 刚启动。
- 未清理 `runs/invalid_round1_devval_leak` 和 `runs/reference_smoke_2026-12-15`；前者是证据，后者仍被文档引用，按约定不动。

### 2026-12-17（扩展数据第三批 5 族完成，15→20）

- 新增 5 族，当前 20 族 / 72 条：`t2d5e8a` Todoist 截止日优先级、`f4a7c2d` 文件内容去重、`s7b3d6e` Splitwise 重复支付清理、`q1c4e7f` Spotify 播放列表合并、`v1e6c3a` Venmo 条件拒绝请求。
- 难度分布：easy 4 族/18 条、medium 10 族/36 条、hard 6 族/18 条；split 为 train 6 / dev 7 / eval 7，每 split 24 条。
- 所有 72 条任务参考解、no-op、负例、合法替代解通过；split/generator/语义/参考解 API 审计 `errors=[]`。
- 第二批 6 族学生 smoke 已完成：1/6（仅 p4d8f1c 成功）；教师 smoke 6/6。
- 第三批 5 族学生 smoke 已完成：3/5（t2/q1/v1 成功，f4/s7 失败）；教师 5/5。前 9 族结果不能外推。
- 监控问题：1977340 在 gpuB 排队超过 monitor 30 分钟有效期，monitor 先过期，作业随后启动；结果文件完整落盘。
- 第二批学生作业为 gpuB `1977241`；旧 monitor 在作业结束前到期/未送达事件，结果文件完整落盘。
- 暂时不继续到 30：先等第三批（以及第二批）学生 smoke，确认难度和 verifier 质量后再筛选 10 个候选。
- 产物：`document/appworld_ext.md` §3.7、`manifests/{b2_task_manifest,b2_split_manifest,family_metadata,semantic_family_audit,reference_solution_audit}.json`、`logs/ext20_*`。

### 2026-12-17（扩展数据第二批 6 族完成，9→15）

- 按 9→15→30 节奏新增 6 族，当前 15 族共 57 条任务：4 个既有族各 6 条，11 个新族各 3 条。
- 新增族：
  - `t1a4c7e` Todoist 逾期任务滚动（easy/train）
  - `f3b7d2a` 文件系统日期归档（medium/dev）
  - `p3c6e9a` 手机闹钟冲突（medium/dev）
  - `p4d8f1c` 手机联系人合并（hard/eval）
  - `f8c2e5b` 文件系统中断归档恢复（hard/train）
  - `s6d9a3f` Splitwise 50% 退款（hard/eval）
- 难度分布：easy 4 族/18 条、medium 6 族/24 条、hard 5 族/15 条；split 为 train 5 / dev 5 / eval 5。
- 所有 57 条任务参考解、no-op、负例、合法替代解通过；split/generator/语义/参考解 API 审计 `errors=[]`。
- 第二批 6 族 teacher smoke：t1/p3/p4/s6 直接成功，f8 重跑成功，f3 trace 在当前任务上重放通过（4/4）；学生校准仍未覆盖第二批，不能外推。
- 产物：`document/appworld_ext.md` 已更新 15 族设计；`manifests/b2_task_manifest.json`、`b2_split_manifest.json`、`family_metadata.json`、`semantic_family_audit.json`、`reference_solution_audit.json`；日志 `logs/ext15_*`。
- 下一步：先对新 6 族做 1 条/族 smoke，再决定是否进入 30 族候选筛选；不一次性批量展开。

### 2026-12-17（9 族扩展数据学生/教师校准 smoke）

- 新增 `document/appworld_ext_calibration.md`；在 0.2.0 开发 root 上跑小规模校准，未使用官方 test，未训练模型。
- 学生：Qwen3-4B-Instruct-2507（vLLM 0.10.2，bf16，temperature 0.2），9 族 × 3 条 = 27 条，max 20 steps。结果 **5/27 = 18.5%**：easy 3/9、medium 2/12、hard 0/6；24 条正常 `completed`，3 条 max_steps。逐族成功：4c 2/3、9a 1/3、7b 1/3、m1 1/3，其余 e1/e2/5e/h1/h2 为 0/3。
- 教师：DeepSeek-V4.1-Flash（thinking enabled，effort low），每族第 1 条 = 9 条，max 25 steps。首次 **7/9 = 77.8%**：easy 3/3、medium 3/4、hard 1/2；5e 首次失败但 trace 重跑成功，h2 25 步上限失败。
- 结论方向：学生 easy > medium > hard，教师明显高于学生；但样本小、无 CI，不能据此改难度标签或声称 MSH 有效。4c 的 transfer 表现（2/3）不能作为未见场景泛化证据。
- 产物：`extension/appworld-dev/scripts/calibrate_families.py`、`aggregate_calibration.py`、`calibrate_9family_student.slurm`；结果 `runs/ext9_calib_student_all27/`、`runs/ext9_calib_teacher_deepseek/`、`runs/ext9_calibration_summary_27.json`；日志 `logs/ext9_calib_1976608.out`、`logs/ext9_calibration_summary_27.log`。
- 下一步：先做失败轨迹标注和 5e/h2 复测，再扩到每族 3 条 × 2 seeds；30 族仍不一次性展开。

### 2026-12-17（GPT 第二轮审查修订：数据质量与语义审计）

- 按 `document/GPT-advice/appworld_0_2_0_review1.md` 逐条核对；不把审查中的待验证判断直接当缺陷，全部以代码/任务数据/日志复核。
- H2 `h2d8a4c`：Verifier 改为从起始账本独立做零和子集划分 DP，要求支付数严格等于精确最少值；参考解也输出最优划分。新增 `min_payments` 私有字段和负例（余额仍为零但非最优的冗余环、超付、错描述、额外支付）；替代最优解接受。
- E1 `e1a7c3d`：题面/目标/参考解统一为“未完成任务”，已完成任务只作 decoy；重新生成 3 条。
- M1 `m1c9d5e`：Verifier 增加目标原标签保留、目标标签集合精确、项目内非目标任务标签集合不变；重新生成 3 条。
- 5e `5e3a9d2`：撤销人为 hard 标签，回到 difficulty 2/medium；重新生成 6 条。pilot 实际难度分布为 easy 15 / medium 18 / hard 6，hard 覆盖不足留待 30 族补齐。
- 新增 `manifests/family_metadata.json`（8 维 0–2 分难度 rubric、语义族、evaluation_role、final_eligible）和 `scripts/audit_semantic_families.py`。9a/4c 同属 `simple_note_tag_edit`，4c 标为 `pilot_transfer_eval`，所有 pilot 族 `final_eligible=false`。
- 修正官方覆盖口径：13 个公开 YAML 是应用组合文件；当前注册 official class 52 个、应用组合 14 个（含 wallet），不能混称“13 个模板族”。
- `document/appworld_ext.md` 增加 §3.4 难度/语义审计、§3.5 既有 4 族完整复核、§5.2 能力矩阵、§5.3 21 个候选池、§7.2 难度校准协议和 §8 审查修订表；`README`/B 线 README 同步。
- 最终静态审计：39/39 `validation_passed=true`，split/generator/semantic/参考解 API 审计 `errors=[]`；4c 的语义跨 split 只产生显式 transfer warning。
- 未做、不能声称已做：Qwen3-4B/强模型/教师难度校准、决定性状态重放、分级帮助、30 族候选生成。下一步先做小规模校准 smoke，再按 9→15→30 扩族；官方 test 继续冻结。

### 2026-12-17（AppWorld 扩展 9 族 pilot 完成；新的扩展文档）

- 新建 `document/appworld_ext.md`，记录扩展数据集构建思路、9 族 pilot、难度/split、质量门槛、30 族路线和论文披露字段；`document/README.md` 已登记。
- 在独立 0.2.0 开发栈新增 5 个模板族，pilot 达到 9 族：
  - `e1a7c3d` todoist 分区批量重命名，easy/train，3 条；
  - `e2f4b8a` file_system 收件箱按扩展名归档 + 排序索引，medium/dev，3 条；
  - `m1c9d5e` todoist 条件标签 + 高优先级，medium/dev，3 条；
  - `h1b6e2f` todoist → simple_note 清单导出 + 批量完成，hard/eval，3 条；
  - `h2d8a4c` splitwise 群组余额结算，hard/eval，3 条。
- 既有 4 族各 6 条；`5e3a9d2` 保持 difficulty 2/medium 并重新生成 6 条。pilot 共 39 条任务。
- 全部任务参考解通过、`validation_passed=true`，测试数固定；新增 5 族的 no-op、部分完成、错对象、错值、多余副作用负例全部被拒绝，合法替代解全部被接受。
- 族级 split：train 3 族（`9a1c4e2`、`5e3a9d2`、`e1a7c3d`）、dev 3 族（`7b2d9f1`、`e2f4b8a`、`m1c9d5e`）、eval 3 族（`4c8e2a7`、`h1b6e2f`、`h2d8a4c`）。`eval` 是扩展池内部留出，不是最终测试集。
- 审计产物：`extension/appworld-dev/manifests/{b2_task_manifest,b2_split_manifest,custom_generator_audit,semantic_family_audit}.json`，`errors=[]`；日志 `logs/ext9_split_audit2.log`、`logs/ext9_generator_audit2.log`、`logs/ext9_semantic_audit.log`。
- 设计调整：H1 改为 todoist + simple_note；H2 改为**精确最少支付**：Verifier 从起始账本独立做零和子集划分 DP，要求实际支付数严格等于最优值，余额容差仅用于 ±0.02 的分数汇总误差。E1 改为只重命名未完成任务，已完成任务作为 decoy；M1 增加目标原标签与非目标任务标签关系检查。
- 根据 GPT 第二轮审查：新增多维度难度 rubric 与 `family_metadata.json`；5e 不强行标 hard；9a/4c 标为同一语义族，4c 改为 `pilot_transfer_eval` 且所有 pilot 族 `final_eligible=false`；官方覆盖口径修正为“13 个公开 YAML 应用组合文件、52 个注册 official class、14 个应用组合”。
- 下一步：在修订后的 9 族上做小规模学生/教师难度校准；通过后再按 9→15→30 扩族，不一次性批量生成；官方 0.2.0 test 继续冻结。

### 2026-12-16（P1b 完成；v5 首次失败已修复并重跑）
- P1b `1971456` 在 A6000 完成，耗时 4h12；17 个状态中 `repaired=12`、`multi_step=4`、`error=1`；12 条 repaired 档位为 L0=8、L1=1、L2=2、L4=1。
- 其中 `76f2c72_1`、`b0a8eae_2`、`ccb4494_2` 虽然 `replay_success=true`，但 `replay_mismatch` 非空；`select_clean_repairs` 已排除，未进入 SFT。P1b 实际贡献 9 条干净修复。
- v5 数据 CPU 重建成功：22 条唯一干净修复 × repeat 3 + 221 warm-start = 287 条；`data/full/round1_v5_mix.jsonl`。
- 首次 v5 SFT `1971457` 启动 1 秒失败：`ModuleNotFoundError: No module named 'msh'`。根因是直接执行 `scripts/build_round1_sft.py` 时 `sys.path[0]` 是 `scripts/`，没有 `project/msh`；v3/v4 不执行 build 脚本所以未暴露。
- 已给 `round1_v5_sft.slurm` 加 `PYTHONPATH=$MSH/project/msh`；重新提交 SFT `1972336`，并提交依赖评测 `1972337`（dev_sel，2 workers，seed=100，afterok）。
- v5 SFT `1972336` 已完成（8m32s），`train_loss=0.4440`，adapter 已保存到 `runs/full/round1_v5_sft/adapter`。
- 首次评测 `1972337` 只跑了 3/30 题：`g1_eval.slurm` 默认 `EVAL_N=3`，在 `per_scenario=0` 下 `select_ids` 取 manifest 前 3 题；该 `tgc_loaded=1/3` 不能作为正式结果。
- 已把 `g1_eval.slurm` 默认改为 `EVAL_N=30`，提交完整 dev_sel 评测 `1972426`（gpu-A6000，2 workers，seed=100，同一输出目录补跑剩余 27 题）。
- v5 完整 30 题结果：TGC **14/30 = 0.467**、SGC **0.300**；θ0 同配置 13/30=0.433、SGC 0.100；v4 13/30=0.433；v3 pilot 18/30=0.600。
- 配对场景 bootstrap：v5−v3 = **−13.3 pp**，95% CI **[-36.7, +10.0]**；v5−θ0 = **+3.3 pp**，95% CI **[-20.0, +26.7]**。均跨零。v5 未显示稳定增益，也未追上 v3；不能声称 MSH 已初步有效。
- 固定状态 a* NLL probe 完成：base 0.8717、v3 0.3917、v5 0.3876；v5 与 v3 基本持平（8 条更低、5 条更高），说明 v5 仍学到了决定性动作，但局部学习没有迁移到完整任务。当前更像局部拟合/遗忘，而不是动作信号无效。
- 已提交 v5 的多评测 seed 对照：`1972565`（seed101）和 `1972567`（seed102，afterok 1972565），同一 adapter、同一 30 题 dev_sel；用于判断 v5 与 v3 的 −4 题差异是否只是评测 seed 波动。
- v5 三 seed 均为 14/30；为避免把单轮负结果当成方法失败，启动保守学习率对照：同一 v5 数据、同一 canonical 初始化、`lr=5e-5`（原 1e-4），SFT `1972776` 已完成（`train_loss=0.4477`，adapter `runs/full/round1_v5_lr5e5_sft/adapter`）。
- lr5e5 seed100 完成：**17/30、TGC 0.567、SGC 0.300**，比 v5 的 14/30 +3，比 θ0 seed100 的 13/30 +4，接近 v3 seed100 的 18/30。
- lr5e5 seed101 完成：**16/30、TGC 0.533、SGC 0.200**；v3 seed101 17/30，θ0 17/30，均 −1。
- lr5e5 seed102 完成：**21/30、TGC 0.700、SGC 0.400**。三 seed 汇总：lr5e5 54/90=0.600，v3 49/90=0.544，θ0 47/90=0.522，v5 42/90=0.467；SGC 均值 lr5e5/v3/θ0=0.300/0.300/0.200。三 seed bootstrap：lr5e5−v3 +5.6 pp CI [-10.0,+20.0]；lr5e5−θ0 +7.8 pp CI [-7.8,+24.4]；lr5e5−v5 +13.3 pp CI [-0.0,+28.9]。方向偏正但全跨零；保守学习率挽回了 v5 退化，支持“更新过强/遗忘”，尚不能称显著有效。
- 用 P1b repairs 做了 H 侧 CPU 预检：`build_catalog(n_min=3)` 得到 4 个簇（unlocated n=14、其余 n=1），全部路由为 internalize，`round_harness_probe` 的 externalize candidates=0。即当前 P1b 画像没有满足 n_min=3 的外化簇；完整 round 的 H 更新应记录为 no-op，而不是硬造组件。
- 首次 pilot `1972802` 因 `sbatch --export` 用逗号分隔环境变量，`TASK_IDS` 只传入了第一个任务（diagnose rollouts=1），已取消；不能把这个残缺 run 当作完整 round。
- 已用 `export` + `--export=ALL` 修正并重新提交完整闭环 pilot `1973373`：canonical θ0、6 个 train 状态（m=n=2）、9 个 dev_val 场景、10 个 dev_sel 场景。
- pilot stage A 完成：6 个 train 状态实际 rollout=6；3 个失败；profile 得到 2 个簇，`unlocated`（2 个，route=defer）和 `wrong_action`（1 个，route=internalize）；SFT 只保留 1 条内化修复。H proposal/audit 仍然 externalize=0，H 保持 H0（no-op），这是 n_min=3 下的真实结果。
- stage B 完成：1 条内化修复、`train_loss=0.4567`，theta1 adapter 已生成。
- stage C dev_val 完成：9 题、TGC 0.444、5 个失败；随后 teaching 阶段暴露代码 bug：`round_teach.py` 的 `repair_factory` 返回 `Repairer` 对象，而 `TeachingEvaluationBackend` 按 callable 调用，报 `TypeError: 'Repairer' object is not callable`。任务 `1973373` FAILED。
- 已修复 `repair_factory` 返回 `lambda traj: repairer.repair(traj)`，新增 `round_resume_stage_c.slurm`，复用已有 diagnosis/model/dev_val 产物，提交 `1973714` 续跑 teaching G + 2×2。
- `1973714` 在 teaching 第 3 个 dev_val 失败处收到教师 API **429 account-level concurrent requests limit**（deepseek-v4-1-flash-economy），任务失败；不是代码逻辑错误。
- 已给 `round_teach` 增加 `--m/--n` 控制，使用 `m=n=1`、`TEACH_WORKERS=1` 降低教师并发，重新提交 `1973977`。
- `1973977` 的 old_eval 5 个失败已完成，但在 teaching proposer 的第一个请求又遇到 429；说明是共享账号级并发限制，不是分步采样并发。
- 已把 `ChatModel` 的 429 重试改为 10 次、指数 backoff（5→60s），并重新提交 `1974208`。
- `1974208` 的 teaching 已完成：old/new coverage 均为 0.6、kappa_bar 0.0；3 个 proposal 均因配对目标 CI 下界不正而被拒绝，`accepted_events=0`，G 保持 version 0。这是正确的拒绝/回滚行为，不是失败。
- 当前进入 2×2 eval（theta0/theta1 × H0，10 个 dev_sel 场景）；H 仍为 no-op。
- 原 `1974208` 在 teaching 完成后 eval 阶段未继续发请求，已取消并拆出 eval-only `1974702`（同一 theta0/theta1、10 题）；不改动已完成的 teaching 结果。
- 2×2 完成：theta0/H0 = 5/10（TGC 0.500），theta1/H0 = 6/10（TGC 0.600），+1 题；pilot 闭环跑通，但 H 无外化组件、G 无接受 proposal，不能作为 MSH 有效性证据。详见 `experiment_results.md` E11。
- 已把 P1b 诊断与 lr5e5 组合为一个 replay round `round_lr5e5_20261217`：复用 P1b repairs/profile/routing，theta1=lr5e5 adapter；执行 dev_val → teaching G → 完整 30 题 2×2（theta0/theta1 × H0）。作业 `1974786` 已提交并运行。
- lr5e5 replay dev_val：9 题、TGC/SGC 0.889（8/9），只有 `b119b1f_1` 失败；H externalize=0（no-op）。
- lr5e5 teaching：3 个 proposal 均因 objective CI 下界不正被拒，G 保持 version 0。
- 原 `1974786` 在 teaching 后同样停在 eval 前，已取消；拆出完整 30 题 2×2 评测 `1975157`（theta0/theta1 × H0）。该轮是 replay round，不是新的独立诊断。
- seed101 完成：v5 14/30（SGC 0.2），v3 17/30（SGC 0.3），θ0 17/30（SGC 0.2）；v5 相对两者都是 −3 题。
- seed102 完成：v5 14/30（SGC 0.2）。三 seed 汇总：θ0 47/90、v3 49/90、v5 42/90。三 seed 场景 bootstrap：v5−v3 = −7.8 pp，95% CI [-16.7, +1.1]；v5−θ0 = −5.6 pp，CI [-17.8, +7.8]；v3−θ0 = +2.2 pp，CI [-8.9, +13.3]。v5 三个 seed 全是 14/30，稳定低于 v3/θ0；v3 仅弱正向，不能称 MSH 已初步有效。

### 2026-12-16（B 线 B0/B2 pilot：独立 0.2.0 环境 + 任务生成打通）
- 按用户要求，在 A 线等 GPU 期间用 CPU 搭建 B 线隔离环境：`extension/appworld-dev/{repo,env,root}`，AppWorld `0.2.0.dev0`、commit `42b5bcf`、Python 3.11.18，未写入旧版 `dataset/appworld`。
- 依赖踩坑：最新 pydantic 2.14 + fastapi 0.168 在 import 阶段报 `match_type()`；fastapi 0.168 还移除了 `Path(..., embed=...)`。固定 `pydantic==2.12.5`、`fastapi==0.121.3`、`starlette==0.50.0` 后正常。
- 登录节点自建 small-scale base DB 时，`amazon`/`venmo`/`splitwise`/`todoist` 多次被外部 `SIGKILL`（rc=137，RSS 约 240 MB，无项目 cgroup OOM 计数）。改为下载官方 `data-0.2.0.bundle`（34,908,601 bytes）到 `root_official`，解包后 12 个 base DB 全部完整、约 135 MB；开发 root 使用该完整库，并移除 test 列表。早期 small-scale 目录以 `*_smallscale_*` 归档。
- B2 实测：
  - 官方 `simple_note` 生成器 `cf6abd2` 生成 3 条同模板实例，全部通过（每条 8 个 verifier 测试，no-op 1/8）；
  - 单应用新模板 `9a1c4e2`（“给所有 quotes 笔记加新 tag 并取消置顶，其他笔记不动”）生成 6 条，全部通过（每条 5 个测试，no-op 1/5）；
  - 跨应用新模板 `7b2d9f1`（“把 quotes 笔记备份到 file_system 并取消置顶”）生成 6 条，全部通过（每条 5 个测试，no-op 0/5）；
  - 条件式新模板 `4c8e2a7`（“只处理 pinned quotes 笔记，替换 tag 并取消置顶”）生成 6 条，全部通过（每条 5 个测试，no-op 1/5）；
  - 多阶段新模板 `5e3a9d2`（“给 unpinned quotes 笔记追加归档行，并创建标题索引笔记”）生成 6 条，全部通过（每条 5 个测试，no-op 0/5）；
  - 单应用负例 `no_op`、`wrong_target_only`、`partial_targets`、`wrong_tag_value`、`wrong_pinned`、`extra_target_edit` 全部被拒绝；跨应用负例 `no_op`、`missing_file`、`wrong_content`、`extra_file`、`missing_unpin`、`extra_note_edit` 全部被拒绝；条件式负例 `no_op`、`partial_targets`、`wrong_tag_value`、`still_pinned`、`edit_unpinned_decoy`、`extra_note_edit` 全部被拒绝；三类合法替代解均被接受。
- 产物：`document/appworld_b_line_pilot.md`、`extension/appworld-dev/manifests/environment_manifest.json`、`extension/appworld-dev/scripts/{collect_manifest.py,export_task_manifest.py,audit_task_pool.py,audit_custom_generators.py,negative_verifier_check.py,negative_verifier_cross_app.py,negative_verifier_quote_archive.py,negative_verifier_note_archive.py}`、`extension/appworld-dev/configs/custom_generators.yaml`、`extension/appworld-dev/repo/generate/tasks/task_generators/{msh_dev_simple_note.py,msh_dev_note_backup.py,msh_dev_quote_archive.py,msh_dev_note_archive.py}`。
- 边界：新版只作为扩展开发环境，不能替代 0.1.3 正式 benchmark；官方 test_normal/test_challenge 全程未使用，开发 root 不含 test 列表。模板族级 split 审计已完成：`9a1c4e2`/`5e3a9d2`→train、`7b2d9f1`→dev、`4c8e2a7`→eval，4 族各 6 条共 24 条，审计无重复指令/无官方 train/dev id 重叠；官方 `cf6abd2` 仅作 reference，已移到 `tasks_reference/`。另加 `configs/custom_generators.yaml` + `scripts/audit_custom_generators.py`：4 个生成器均通过官方 `validate_setup_code`/`validate_solution_code`/`validate_evaluation_code`，YAML 元数据、任务数、split 和负例日志审计 errors=[]。

### 2026-12-16（新增正式实验记录 experiment_results.md）
- 新建 `document/experiment_results.md`，按 E1–E9 记录 warm-start、F0、P1 m1/m2、迭代修复、round1 v1/v3/v4、当前 P1b/v5 的配置、数据来源、指标、结论和问题。
- 明确排除 smoke/G0/G2/v2 等过期试跑；后续每个正式实验完成后同步更新该文件，便于外部分析。
- `document/README.md` 已登记该文件。

### 2026-12-16（AppWorld 扩展任务池可行性评估）
- 浅克隆 main 与 v0.1.3.post1；main commit 42b5bcf（0.2.0.dev0），tag 66ad809。main 有 `generate/data/all.py`、TaskGenerator DSL、`generate_and_validate_tasks.py`、13 个 YAML 场景族和完整验证器；base DB 生成 45–60min 且不需要 LLM。
- **关键阻塞**：当前项目是 appworld 0.1.3/data0.1.0；main 生成栈要求 DB 0.2.0，`BaseTaskGenerator` 会拒绝 0.1.0；v0.1.3 公开 tag 没有 `generate/` 目录，0.1.3 生成器在 protected bundle/private repo。
- 已下载 main 的 LFS bundles 并解包 task generators 到 `code/repos/appworld/generate/tasks/task_generators/`（仅项目内审阅，遵守不公开再分发）。
- 结论与路线写入 `document/appworld_task_generation_feasibility.md`：近期不生成；后期优先在 0.1.3 上写 3–5 个自定义 pilot（phone/venmo/splitwise/spotify/simple_note/file_system，避开 Amazon/Gmail），按模板族隔离，官方 test 全程冻结；或另建独立 0.2.0 生成环境但不得混入当前 benchmark。

### 2026-12-16（固定状态 probe：v3 的 a* NLL 0.392 vs canonical 0.872）
- 新增 `scripts/probe_repair_nll.py`（H100 前向，无教师）：13 条 train-only 修复，比较 canonical / v3 / v4 对 a* 的 token NLL。
- 结果：canonical **0.872**、v3 **0.392**、v4 **0.483**。v3 确实学会了决定性动作，v4 弱于 v3；v3 的 TGC 不稳定更可能是局部学习未稳定迁移/评测样本小，而不是完全没学到。
- probe 结果已写入 `experiment_results.md` E9；v5 完成后继续用同一 probe 对比。

### 2026-12-16（P0 修复：κ 权重被归一化抵消；改为 token 数分母）
- GPT 审计指出并已从代码确认：Repair-Only 样本内所有监督 token 共享同一个 κ 权重时，`sum(w*CE)/sum(w)` 会把 w 约掉；E7/E8 实际上没有有效 κ 加权。
- `weighted_causal_lm_loss` 改为 `sum(w*CE)/count(valid labels)`，并加单测：全 1 权重等于普通 CE；权重放大 2 倍，loss 放大 2 倍。6 tests passed。
- v3/v4 结果保留为“Repair-Only vs Repair+Suffix”的监督范围比较；v5（1971457）将首次使用修正后的 κ 加权目标。v5 数据仍为 train-only + Repair-Only，P1b 完成后构建。
- canonical warm-start 权重全为 1，不受该归一化改动影响；其 8× gradient accumulation 历史问题另记。

### 2026-12-16（P1b 迁移：gpuB 计算节点无教师 DNS）
- P1b 在 gpuB 上 4/17 全部 `locator: chat failed Connection error`；`srun` 诊断：gpuB 计算节点 `/etc/resolv.conf` 指向 172.22.2.254，但 `getent hosts ark.cn-beijing.volces.com` 失败，Ark IP 443 也不可达。**gpuB 不能调教师 API**。
- 已取消 gpuB P1b 和依赖的 v5 链；P1b 重提 **1971456** 到 A6000（教师网络可用），6h，m=n=2，17 个 train 状态；v5 SFT **1971457**（gpuB）和评测 **1971459** 依赖它。
- 结论：模型 SFT/评测可以用 gpuB/H100；教师修复必须 A6000/L20。后续作业按网络能力分区，不重复浪费。
- v3 多 seed 汇总仍为不显著（净 +2/90，CI [-0.089,0.144]），v5 目标是把 train-only 干净修复从 13 扩到 25–30。

### 2026-12-16（v3 多 seed 汇总：不显著；启动 P1b 扩数据）
- v3 vs θ0，3 个 rollout seed 各 30 题：seed100 13→18、seed101 17→17、seed102 17→14；合并 90 配对：净 **+2**，均值 +0.022，95% CI **[-0.089, 0.144]**。**v3 没有跨 seed 稳定增益**，不能宣称 MSH 已有效。
- 直接原因之一：train-only 干净修复只有 13 条，L0 7、L2 4、L1 1、L4 1；修复动作监督量太小，且多为模型本就会的状态。
- 已从剩余 train 失败中分层选 **17 个新状态**（每场景 1 个）到 `runs/full/p1b/src/`，提交 **1971431**（gpuB，1 GPU，6h，m=n=2，locator high/help low）做 P1b 扩展修复。
- 提交 **1971432**：P1b 完成后自动合并 p1/p1_m2/p1_iter/p1b 的 train-only 干净修复，构建 Repair-Only v5 数据并训练；**1971433**：v5 dev_sel 评测（依赖）。
- 目标：把 train-only 干净修复从 13 条扩到约 25–30 条，再判断 MSH 是否产生稳定增益。

### 2026-12-16（v4 Repair+Suffix 无增益：0.433）
- v4 Repair+Suffix SFT `train_loss=0.486`，dev_sel 30 题：**TGC 0.433（13/30）、SGC 0.10**，与当前 θ0 相同，低于 v3 Repair-Only 0.600。
- v4 vs v3 配对：n11=9、n10=9、n01=4、n00=8，净 -5；说明把成功后缀/前缀重新纳入监督会稀释决定性动作信号。
- 当前结论：**Repair-Only 明显优于 Repair+Suffix**；后缀不是当前瓶颈，动作监督强度才是。后续主线暂用 Repair-Only，并扩 train-only 数据，而不是继续加后缀。
- seed 101/102 的 θ0/v3 评测仍在跑。

### 2026-12-16（同代码 θ0 复测 0.433；v3 与当前基线配对 +5）
- 当前代码、同 dev_sel 30 题、同 seed 下 θ0 baseline 复测：**TGC 0.433（13/30）、SGC 0.10**；旧记录 0.533（16/30）与本次差 3 题，说明单次 30 题评测有明显采样波动，不能再用旧 0.533 当唯一基线。
- v3（Repair-Only）对当前 θ0：n11=10、n10=3、n01=8、n00=9，**净 +5 题**；FRR=0.471、SRR=0.769；配对 bootstrap delta=+0.167，95% CI **[-0.033, 0.367]**，接近显著但仍跨 0。
- v3 对旧 θ0 为净 +2；两套基线都为正，但需要多 rollout seed/多训练 seed 才能下结论。
- v4 Repair+Suffix SFT 正在 H100 运行；v4 评测依赖等待。

### 2026-12-16（v3 首次正增益：dev_sel TGC 0.600 vs 0.533）
- v3 Repair-Only SFT（train-only 13 条 ×3 + warm-start 221，修正 Trainer scaling）完成，`train_loss=0.458`；adapter `runs/full/round1_v3_sft/adapter`。
- dev_sel 30 题：**TGC 0.600（18/30）、SGC 0.30**；baseline 0.533/0.30。配对 n11=11、n10=5、n01=7、n00=7，FRR=0.500、SRR=0.688；Delta=+0.0667，配对 bootstrap 95% CI **[-0.167, 0.267]**，点估计正、尚未显著。
- 说明：修复 dev_val 污染、保留 a*、修正 8× 缩放后，MSH 数据第一次产生正向信号；但 30 题/单 seed 证据不足，需要同代码 θ0 复测、v4 Repair+Suffix 和多 seed。
- 已提交 **1971163** 当前代码 θ0 复测；**1971164** Repair+Suffix v4；**1971165** v4 评测（依赖）。

### 2026-12-16（确认 8× 缩放 bug；v3 修正版已运行）
- `WeightedTrainer` 加 `model_accepts_loss_kwargs=False` 后，warm-start 8 条、accum=8、1 step 的 loss 从预期约 3.9 降到 **0.487**，确认为 HF Trainer 对 Qwen3 `**kwargs` 的 loss scaling 误判；修复有效。
- 这也解释了 round1 的 `train_loss=4.001`：约为 8×0.5，不是数据本身异常。之前 warm-start 也受同一缩放影响（其 0.533 也是 8×放大后的记录；模型本身有效）。
- v2 SFT/eval 已取消；v3 **1971082** 用修正 Trainer + Repair-Only train-only 数据重跑，**1971083** 依赖它做 dev_sel 评测；当前 v3 SFT RUNNING。
- 仍未评估：修缩放后 warm-start 是否应重训以对齐训练协议；先看 v3 是否带来正增益，再决定是否重训 θ0。

### 2026-12-16（发现 8× loss/梯度缩放风险；暂停 v2 重跑）
- 对照：train-only extra（4 条）accum=1、1 step：loss **0.953**；warm-start 4 条 accum=1：**0.413**；fresh LoRA：**1.033**。说明 extra 数据本身不是 4.0 的直接来源。
- 检查 HF Trainer：Qwen3 forward 含 `**kwargs`，Trainer 判定 `model_accepts_loss_kwargs=True`，因此不会按 gradient_accumulation_steps 再除 loss；而 `WeightedTrainer` 的自定义加权 loss 没有按 `num_items_in_batch` 归一化。结果可能是：8 个 micro-batch 的 loss/梯度被放大 8 倍，4.001 ≈ 8×0.5。
- 已在 `WeightedTrainer.__init__` 加 `self.model_accepts_loss_kwargs = False`，让 Trainer 按 accum 做标准缩放；提交 **1971074**（warm-start 8 条，accum=8，1 step）验证。预期 loss 约 0.4–0.5，而不是 3–4。
- 暂停 v2 SFT/eval（1970991/1970992），避免用未确认的 8× 梯度继续；确认修复后再跑 v3。数据根因仍是：dev_val 污染 + 修复动作截断，二者已修。

### 2026-12-16（根因：修复动作被 head+tail 截断；加入 Repair-Only）
- 对 13 条 train-only 干净修复做 token 审计：**至少 4 条的 $a^\star$ 在 12K head+tail 截断后不在训练 token 内**（`22cc237_1`、`34d9492_1`、`ce359b5_1`、`e3d6c94_2` 等）；这意味着原 round1 full-splice SFT 可能根本没学到修复动作，是比 dev_val 泄漏更直接的内化失败根因。
- 新增 `make_repair_only`：保留合法前缀作为上下文，只监督决定性动作，把 $a^\star$ 放在序列末尾，保证 tail 一定保留；`build_round1_sft --repair-only` 可生成。
- 新数据 `data/full/round1_repair_only_mix.jsonl`：13 条 train-only 干净修复 × repeat3 + 221 warm-start = 260 条；审计确认 13 条动作都有监督 token。
- 尚未训练；等 train-only extra 1-step loss 诊断（1970451）后提交受控 Repair-Only round1。全量测试 75+ 通过。

### 2026-12-16（审计确认 round1 混入 dev_val；标记 invalid，改 train-only）
- 逐条核查 `round1_mix.jsonl`：18 条干净修复中 **7 条来自 dev_val**，54 条 extra 记录中 **21 条来自 dev_val**；221 条 base 全为 train。该 round1 SFT 违反“dev_val 只给教学 harness、不进入 SFT”的协议，**round1 adapter 与评测标记 invalid_for_official_protocol**。
- 已归档到 `runs/invalid_round1_devval_leak/`（adapter、eval、diag）和 `data/invalid_round1_devval_leak/`（旧 mix/extra）；不删除，保留证据。
- 已给 `sft_data.select_clean_repairs` / `build_round1_sft` 增加 split 硬过滤，默认只允许 train；旧 round1 的 dev_val 记录不会再进入训练。
- 新建 train-only mix：`data/full/round1_train_mix.jsonl`，13 条唯一干净 train 修复 × repeat 3 + 221 warm-start = **260 条**。
- 文档同步：方法文档 §6.6、`experiment_protocol.md`、`full_framework_design.md` 明确“dev_val 修复可做教学/P1 统计，但不得进入 SFT”。
- 仍待定位 round1 `train_loss=4.0`；extra-only 1-step 诊断 1970424 仍排队。

### 2026-12-16（round1 dev_sel 结果：0.500，无增益；启动 SFT loss 对照）
- round1 adapter dev_sel 30 题：**TGC 0.500（15/30）、SGC 0.20**，低于 canonical warm-start 的 0.533 / 0.30；28 completed、2 max_steps。**不能视为正增益，不进入 F2。**
- 已提交 **1969806**（A6000，30m）做三组 1-step 对照：warm-start 数据 + init canonical、round1 mix + init canonical、warm-start + fresh LoRA；用于判断 loss=4.0 是续训路径、加权 loss，还是新增修复数据造成。
- 目前不重训、不启动 F2；先定位再决定。

### 2026-12-16（round1 SFT 完成，但 train_loss 异常待查）
- 1969662 COMPLETED（30m）：275 条 round1 mix，从 canonical adapter 继续 1 epoch；adapter 保存到 `runs/full/round1_sft/adapter`。
- **异常**：`train_loss=4.001`，逐段 4.16→3.70，而 canonical warm-start 训练 loss≈0.53。数据标签/权重检查正常（base 样本 824 监督 token，extra 样本 1719；权重和正常），adapter 权重与 canonical 接近。
- 1969663 dev_sel 评测已启动（adapter round1）；先等 TGC，再判断是 loss 口径/数据混合问题还是续训适配器未生效。**在确认前不把 round1 adapter 当作有效结果，也不据此进入 F2。**

### 2026-12-16（P1 m=n=2 复核 + 迭代修复完成；round1 SFT 已提交）
- **1967872 m=n=2** COMPLETED（5h35m）：24 状态中 **20 repaired、4 multi_step**（raw 83%）；干净 repaired（排除 replay mismatch）**18/24 = 75%**，与 m=n=1 的干净 17/24 一致。档位：L0 10、L2 5、L4 3；m2 明显把选择推向更弱帮助。0 error。
- **1967874 迭代修复** COMPLETED（2h25m）：6 个 multi 中 4 repaired、2 multi；其中干净仅 2 条（`cf6abd2_1` L1、`383cbac_1` L4），另 2 条 replay mismatch；iter 没有新增干净状态。说明 replay mismatch 是当前主要数据质量问题。
- 干净数据构建：`scripts.build_round1_sft` 读取 m2+iter，过滤 replay mismatch 并按 task 去重，保留 **18 条修复**；与 warm-start 221 条混合、修复数据 repeat=3，得到 **275 条** `data/full/round1_mix.jsonl`。
- 已提交 **1969662**：从 canonical warm-start adapter 继续 LoRA-SFT 1 epoch/12k；**1969663**：依赖 afterok，dev_sel 30 题评测 round1 adapter。
- 当前两作业排队；无其他 GPU 作业。

### 2026-12-15（P1 复核与迭代修复已排队）
- **1967872**：同一 24 状态 $m=n=2$ 复核，A6000 1 GPU，10h，输出 `runs/full/p1_m2/`；用于确认 75% 不是 $m=n=1$ 采样偶然。
- **1967874**：6 个 multi_step 的迭代修复（`e3d6c94_2,cf6abd2_1,6ea6792_1,383cbac_1,afc0fce_1,29caf6f_2`），`--iterative --max-fix 3`，6h，`--dependency=afterok:1967872`，输出 `runs/full/p1_iter/`。
- 两作业均在队列，m2 第 1、iter 依赖等待；只占 1 张卡，不并行烧资源。

### 2026-12-15（P1 24 状态完成：18/24 可修复，75%）
- 1966632 COMPLETED（约 4h）：24 个分层失败状态，$m=n=1$，locator high / help low。
- **18 repaired / 6 multi_step，单步可修复率 75%**，显著高于 30% Go/No-Go。
- 档位分布：$L_0$ 9、$L_1$ 1、$L_2$ 1、$L_4$ 7；per-token $\hat\kappa$ 0–1.19，L0 多为 0，L4 多在 0.77–1.19，L1=0.082、L2=0.007。
- 18 条 repaired 的 verifier：17 条 `replay_success=true` 且 mismatch 为空；`b119b1f_2` 成功但 `replay_mismatch=[46]`，来自请求上限错误后的空动作，暂标记为“成功但需复核”，不默认进入 SFT。
- 教师成本：locator 24 次、prompt 172k / completion 377k / reasoning 364k、约 4354s；help 17 次、82k prompt / 5.6k completion、约 175s。
- 导出 `runs/full/p1/export_repairs.jsonl`：18 条，6 条 multi_step 跳过，0 error。profile/teacher_usage 在 `runs/full/p1/repairs/`。
- 结论：MSH 单步修复在更大样本上成立；但 $m=n=1$ 有噪声（`29caf6f_2` 首跑 L4、这次 multi_step），下一步需 $m=n=2$ 复核并对 6 个 multi_step 做迭代修复。

### 2026-12-15（P1 首跑因 locator 输出截断停止；修正后重提）
- P1 1966179 在 3/24 时停止：`22cc237_1` 的 locator high effort 返回 24,000-token 截断内容，JSON 不完整，`_parse_json` 报 `no JSON in teacher reply`。
- 诊断确认不是网络/服务故障：高 effort 下 reasoning 很长，原 `max_tokens=24000` 被耗尽；单独调用 `max_tokens=48000` 后返回 19,458 completion tokens，JSON 正常，候选为 `[15,34,36]`。
- 修复：`TeachingHarness` 支持 `MSH_LOCATOR_MAX_TOKENS`（默认 48,000）和 `MSH_HELP_MAX_TOKENS`（默认 12,000）；locator 解析失败自动重试一次；help/locator 已支持独立教师客户端（定位 high、帮助 low）。
- 首跑 3 条修复轨迹归档到 `runs/reference_smoke_2026-12-15/p1_partial_1966179/`；P1 重提 **1966632**（A6000，6h，24 状态，m=n=1，locator high/help low），当前 PENDING 第 1。
- 同一批状态单条 L0/L4 修复约 4–16 分钟，24 条需要更长时限，因此 P1 时限从 3h 调到 6h。

### 2026-12-15（P1 24 状态修复已提交）
- 从 F0 失败中按场景分层选 **24 个状态**（16 train + 8 dev_val，每场景最多 1 个，优先 max_steps），源轨迹在 `runs/full/p1/src/`，清单 `runs/full/p1/selected.json`。
- 提交 **1966179**（A6000，1 GPU，3h）：单一 MSH 全阶梯，$m=n=1$，`kappa_max=10` 仅记录不拦，canonical warm-start adapter，`repair_demo --locator-effort high --help-effort low`。
- 输出：`runs/full/p1/repairs/`、`runs/full/p1/export_repairs.jsonl`；目标统计单步可修复率、L0–L4、per-token kappa、verifier、教师成本。
- 当前 PENDING 第 1；监视器/后台监听已挂。

### 2026-12-15（F0 全量 rollout 完成）
- Job **1965299** COMPLETED，约 1h17m；完整 **train 90 + dev_val 27**，0 个 context 错误，7 条轨迹触发 32k 窗口截断。
- **train H0**：TGC **0.500（45/90）**，SGC **0.200**，95% CI [0.378, 0.622]；82 completed、8 max_steps；失败 45（37 completed 近失、8 max_steps）。
- **dev_val H0**：TGC **0.556（15/27）**，SGC **0.111**，95% CI [0.407, 0.704]；26 completed、1 max_steps；失败 12（11 completed 近失、1 max_steps）。
- 失败清单写入 `runs/full/failures/train.json`（45）和 `devval.json`（12）；F0 数据在 `runs/full/rollouts/{train,devval}_h0/`。
- 结论：warm-start 学生 + H0 在完整 train/dev_val 上约 50–56% TGC，失败主要是 completed 近失，适合进入 P1；context 策略有效，未再出现 400 context 错误。

### 2026-12-15（登录节点代理工具与直连测试）
- 直连测试（login01，无代理）：GitHub 网页/API/tarball、`git clone`、Gitee、阿里云 PyPI、hf-mirror 文件下载可用；arXiv、HuggingFace 直连、Google/Bing、OpenReview/ACL/NeurIPS/CVF 不可用；Crossref API 可用。
- 新增项目内 `tools/proxy/`：`proxy_on.sh`、`proxy_off.sh`、`check_proxy.sh`、`local_ssh_config.example`、`README.md`。不修改项目外文件。
- 当前登录节点无 7897 监听；`check_proxy.sh` 显示 direct GitHub 200、arXiv 000，代理未建立（需用户在本机 `ssh -R`）。
- 只用于登录节点检索/下载；GPU 计算节点不接代理。

### 2026-12-15（context 窗口策略实现并修正计数 bug；F0 重跑）
- 用户选择“统一窗口截断”。新增 `msh/context.py`：保留初始 system/task + 最近 assistant/observation 对，插入 `[Context note]`，prompt 预算 32768、生成预算 3000；`ReactCodeAgent.fit_history` 与 `Repairer._context` 统一使用。
- **发现并修正**：`tokenizer.apply_chat_template(tokenize=True)` 返回 `BatchEncoding`，原实现用 `len(ids)` 只数到 2 个 key，导致从未真正截断。改为取 `input_ids` 再计数；真实 Qwen tokenizer 验证：40k 上下文可截到 3,588/4,096。
- 旧 F0 的 31 条轨迹归档到 `runs/reference_smoke_2026-12-15/f0_partial_1965054/`（旧策略不一致，不混入正式数据）。
- F0 重跑 **1965299** 已提交（A6000，1 GPU，4h，完整 train 90 + dev_val 27，`MSH_PROMPT_BUDGET=32768`）；当前 PENDING 第 1。测试 **74 passed, 4 skipped**。

### 2026-12-15（F0 因上下文溢出暂停，待定 context 策略）
- F0 1965054 运行到 train **31/90** 时手动取消；已完成轨迹保留在 `runs/full/rollouts/train_h0/`，未写 dev_val。
- 两个任务报 `BadRequestError`：`2a163ab_3` 请求 **264,002** tokens、`22cc237_3` 请求 **99,035** tokens，均超过 Qwen3 的 40,960 context；错误来自 AppWorld 长输出 + 40 步累积，不是 vLLM/服务故障。
- 当前 F0 口径会把这类任务算作失败但没有轨迹，既不能用于 MSH 修复，也会让 TGC 分母含 missing。需要先确定统一的 context 策略（截断旧 observation / 只保留最近窗口 / 将 context-overflow 标记为不可修复失败并排除），再重跑/续跑 F0。
- 已停止，不继续烧 GPU；等待用户决定 context 处理方式。

### 2026-12-15（F0 全量 rollout 已提交）
- Job **1965054**（A6000，1 GPU，4h，队列第 1）已提交：canonical warm-start student + H0，完整 **train 90 + dev_val 27**，`max_steps=40`，`seed=100`。
- 输出：`runs/full/rollouts/train_h0/`、`runs/full/rollouts/devval_h0/` 及各自 metrics；用于后续 MSH 诊断和失败集。
- 监视器 + 后台完成监听器已挂；当前 PENDING。该作业只做数据收集，不做方法结论。

### 2026-12-15（全链路 GPU smoke 通过：多 LoRA + 续训 + 矩阵）
- Job **1964809**（A6000，1 GPU，2m27s）COMPLETED：
  - theta0 LoRA alias 生成正常；
  - `--init-adapter` 从 canonical warm-start adapter 继续 1 step，`train_loss=0.718`，adapter 保存到 `runs/full/smoke_1964809/theta1`；
  - theta0/theta1 双 LoRA 同 server 服务，两个 alias 均正常生成；
  - 1 题矩阵 `theta0/theta1 × H0` 写出两个 cell。
- 该 smoke 的矩阵任务 `530b157_1` 是 0/1，原因是 smoke 把 `max_steps` 限制为 5，`stop_reason=max_steps`；**不是**方法或评测链路失败。正式 F0 用 40 步和完整任务集。
- 无功能性错误；只有 PEFT 对 transformers 版本的 FutureWarning。smoke 产物在 `runs/full/smoke_1964809/`。

### 2026-12-15（方法文档去版本化：只保留最终版）
- 最终方法文档已重命名为 `document/MSH_CoEvolution_Research_Proposal.md`，去掉 v0.3.1；头部只保留“当前最终版（持续维护）”，后续方法优化直接改该文件，不再建版本号。
- 将历史方法/评估/旧计划移入 `document/archive_method_docs/`：v0.3、v0.2、v0.1、`idea_assessment.md`、`plan_P0.md`；归档 README 明确只读、不作为当前理论依据。
- `document/MSH_CoEvolution_Research_Proposal.md` 现在**唯一方法理论依据**；其前置文档链接改为归档目录，`plan_P0` 链接同步修正。
- 新增 `document/README.md` 文档索引：方法理论 / 工程实验 / 参考材料 / 历史归档四层，避免后续判断被旧版本干扰。
- 工程文档（full_framework_design、implementation_plan、full_experiment_plan、experiment_protocol、progress）保留；它们不是方法版本，不与方法理论冲突。

### 2026-12-15（全方法框架核心模块落地；无实验）
- 所有 Slurm 作业已停止，`squeue` 为空；旧 smoke 已归档到 `runs/reference_smoke_2026-12-15/`，旧 SFT 数据归档到 `data/reference_smoke_2026-12-15/`；canonical 仅保留 `runs/sft/warmstart_4b_clean_3ep_12k` 与 `data/sft/warmstart_train_combined3_plan.jsonl`。
- 新增 `document/full_framework_design.md`：固定七步编排、外化 schema/触发/接受/剪枝、教学 harness 进化、artifact 布局和实现顺序。明确外化不是全局 prompt 搜索：候选必须来自簇级最小充分帮助，带 provenance/trigger/审计，并通过 dev_sel 配对接受。
- 新增核心模块：
  - `msh/artifacts.py`：run/round manifest、状态快照；
  - `msh/budget.py`：环境/教师/scorer/训练四轴账本；
  - `msh/cluster.py`：按类别 + 帮助文本相似度聚类、n_min 合并/拆分、从 failure observation 数据驱动推断 trigger；
  - `msh/harness.py` 扩展：Trigger/Scope/Provenance/Acceptance、状态局部组件、`hook_spec` 兼容旧 meta.pattern；
  - `msh/externalize.py`：簇种子候选、教师 synthesizer、泄漏审计、接受/剪枝、组件档案；
  - `msh/search.py`：GEPA 式 candidate/evaluate/reflective/proposal/Pareto/paired bootstrap 搜索内核；
  - `msh/teaching_evolution.py`：教学版本诊断、教师提议器、Cov−λκ 配对接受；
  - `msh/round.py`：七步 RoundRunner、2×2 指标、停止条件；
  - `msh/pipeline.py`：可注入 backends 的完整 MSHPipeline（诊断→模型→部署 harness→教学→评测）。
- `RepairResult` 新增 `failure_signature`，`Repairer` 可选 `TeachingVersion`；新增 `msh/component_data.py`（同簇组件文本删除、loss mask 修正）与 `msh/component_eval.py`（dev_sel 配对接受）；新增 CPU 测试（`tests/test_full_framework_core.py`）。全量测试 **68 passed, 4 skipped**。未启动任何 GPU 作业。
- 并发工作流新增 `msh/evaluation.py`（2×2 交互项）与 `msh/baselines.py`；与本轮新增模块互补，不重复。
- 新增真实 backends 与数据管线：`msh/backends.py`（AppWorld 多进程 rollout / Repairer / dev_sel 评测 / 子进程 SFT / 教学评测）、`msh/sft_data.py`（修复数据导出 + 组件感知清理 + warm-start 混合）、`msh/teaching_eval.py`（Cov−λκ 目标）；`VLLMStudent`/`VLLMScorer` 支持显式 LoRA alias，为theta0/theta1 的 2×2 评测做接口准备。
- 完成一轮 dry-run 集成测试：`MSHPipeline` + `RoundRunner` 走通诊断→分流→模型更新→外化接受→教学进化→2×2；全量测试 **70 passed, 4 skipped**。仍未启动 GPU 实验。
- 新增多 LoRA / 2×2 评测工具：`scripts/eval_matrix.py` + `scripts/eval_matrix.slurm`（同一 server 挂载 theta0/theta1 alias，跑 alias × harness 矩阵）；`scripts/component_accept.py`（H0 vs H0+component 的配对接受）。
- 新增 round 阶段脚本：`scripts/round_diagnose.py`（rollout+repair+簇画像）、`scripts/round_train.py`（筛选内化簇、组件感知数据清理、从 theta_t 继续 LoRA）。
- `scripts/train_sft.py` 新增 `--init-adapter`：从当前 adapter 继续训练，而不是每轮重置到 base；`SubprocessTrainingBackend` 已接线。
- 新增 `scripts/round_devval.py`（用当前 theta/H 重建 dev_val 失败集）与 `scripts/round_teach.py`（固定 S_val 上 GEPA 式教学版本提议/接受），补齐第 5 步。**修正**：教学 diagnostics 现在来自 S_val 的旧版本修复记录，而不是 train 诊断集，避免提议器看到不同分布。
- 新增 `scripts/round_cycle.slurm`：单卡串联 diagnosis→训练 theta1→dev_val/teaching→theta0/theta1 × H0/H_t 的 2×2；`bash -n` 通过，尚未提交。
- 新增 `scripts/smoke_full_chain.slurm`：只验证 (1) theta0 LoRA alias、(2) `--init-adapter` 1-step 续训、(3) theta0/theta1 双 LoRA 服务、(4) 1 题矩阵；`bash -n` 通过。当前 A6000/L20 均被其他用户占满，**未提交**，不为排队浪费资源。全量测试 **70 passed, 4 skipped**；仍未启动 GPU。

### 2026-12-15（旧 smoke 归档；启动全量框架 F0）
- 11:57 旧 runs 被归档到 `runs/reference_smoke_2026-12-15/`（adapters/eval/repair/logs 等），README 明确：**旧 smoke 只作参考，不进入后续全量数据/训练/评测**；canonical 保留 `runs/sft/warmstart_4b_clean_3ep_12k` 与 `data/sft/warmstart_train_combined3_plan.jsonl`。我们此前的 P1/SFT/eval 链因重组被取消；P2 等结果保留在归档 README/上一条日志，仅作先验。
- 新建 `document/full_experiment_plan.md`：F0 全量失败集 → F1 P1 → F2 固定档位/选择信号/MSH → F3 加权 SFT 一轮 → F4 分流/三方；新产物一律写 `runs/full/`、`data/full/`。
- canonical adapter 与 warm-start 数据已备份到 `MSH/artifacts/`。
- 读完 `document/full_framework_design.md` 后确认当前硬约束是**“方法实现完成前不启动 GPU 实验”**；已取消 1964441/1964444/1964445，当前无 GPU 作业。
- 补齐设计 §2 唯一缺失模块 `msh/baselines.py`（P2/P3/P4 基线注册表：H0/专家模仿/L0–L4/AHEAD/CausalFlow/random/选择信号/MSH/PSP-SFT/Harness-Zero；路由与系统臂），并加 `tests/test_baselines.py`（5 passed）。不启动实验。
- 补设计 §9 验收缺口 `msh/evaluation.py`：2×2 表、交互项 $I_t$、harness/model gain、配对 bootstrap；加 `tests/test_evaluation.py`。全量测试 **66 passed, 4 skipped**，当前 GPU 队列为空。

### 2026-12-15（外网诊断：HTTP/2 被阻断，HTTP/1.1 可用；已下载相关工作源码）
- 外网不是“完全没网”，也不是代理配置错误：DNS 正常，GitHub/百度/Gitee/火山 Ark 的 TCP 443 可连，TLS 握手成功；但 **curl/git 默认 HTTP/2 在握手后挂起**，加 `--http1.1` 后 GitHub 返回 200。`git -c http.version=HTTP/1.1 clone` 可用。
- `agent.baidu.com:8891` 旧代理 **DNS 无法解析**；环境没有 `HTTP(S)_PROXY`，`127.0.0.1:7890` 也未监听。结论：当前是**网络中间设备对 HTTP/2 的阻断**，不是代理没配好。
- `WebSearch` 工具返回 403（Volcano Ark Console 的 web search 未激活）；`WebFetch` 对 GitHub 域名报安全验证失败。两者是工具侧/策略侧问题，不影响 Bash 直连 GitHub。
- GitHub API 未认证共享出口 IP 已触发 60 次/小时限流；`git clone` 不受影响，后续大规模检索最好提供只读 GitHub token。
- arXiv、HuggingFace、`anonymous.4open.science` 的 443 被阻断；HuggingFace 可用 `hf-mirror.com`，CausalFlow/COVE 的匿名仓库暂不可达。
- 已下载到 `code/repos/`（只读参考）：GEPA、HarnessAdapt-RL、Self-HPO、CoEvo-RSI、WHALE、HiLL、SAGE、Scaf-GRPO、PATS、SkillScaffold、Ecdysis、hal-harness、Qwen-Character/HarnessRL、PSP（仅项目页）；已有的 `code/metaevo-ai_harness-zero` 保留。清单见 `code/repos/MANIFEST.md`。
- 初步源码结论：GEPA 的 `GEPAAdapter` 接口（evaluate / reflective dataset / proposal / acceptance / budget）可以直接映射到教学 harness 和结构性组件搜索；Self-HPO 是“H-step 搜索 + P-step 训练”的交替实现，但只追加不剪枝；HarnessAdapt-RL 的 proposal prompt 明确要求“诊断当前 harness + 跨轨迹证据 + 最小 coherent 修改 + 分类为 tool/hook/guidance”，可作为我们组件提议器的模板。

### 2026-12-15（动态 RecoveryHook 也低于 H0；P2 首轮进行中）
- DevOps 评测 **1963528**（动态 `RecoveryHook`、同 4B 3ep adapter、dev_sel 30）完成：**n_loaded=28/30，TGC=0.3667，tgc_loaded=0.3929，SGC=0.2**；27 completed、1 max_steps。对比纯 $H_0$ 的 **0.533** 和 $H_0+$ 全局规则的 **0.400**，动态 hook 也没有带来收益，当前规则注入方式仍会干扰模型。需要检查 2 条未加载任务与 hook 的误触发/注记格式，不能据此断言“所有局部外化无效”，但**规则式外化必须先过 dev_sel 接受检验，不能默认有益**。
- P2 首轮 **1963542** 正在 A6000 运行（dev_val 前 5 个失败，$m=n=1$，arm=msh/L0/L4/random，同一 vLLM server）：
  - `msh` 臂 **5/5 repaired**，档位 L4×3、L2×1、L1×1，verifier 重放均成功、无帮助残留；
  - `L0` 臂 **0/5**（含 multi_step），说明“只重采样”不足以修复这些状态；
  - `L4` 臂已跑 4 个：2 repaired、2 multi_step；`random` 尚未开始。
  - 这是 $m=n=1$ 的 smoke，不能作为最终结论；但它给出了“档位选择有意义、$L_0$ 单独不够”的首个同失败集对照。
- 后续依赖链：`1963543 P1 10 状态 → 1963544 首轮加权 SFT → 1963545 dev_sel 评测`，均在等待 1963542。

### 2026-12-15（H0+ 全局恢复规则证伪；动态 hook 与 P2/P1 链启动）
- 完整 H0+ 全局恢复组件（auth/param/var/loop/submit 五条规则加到初始 prompt）：**dev_sel TGC=0.40（12/30）、SGC=0.20**，低于 H0 的 **0.533 / 0.30**；配对 24 题 H0 12/24 → H0+ 10/24，平均 completion token **+659**。`4ec8de5_1`、`d4e9306_3`、`37a8675_1`、`0d8a4ee_2` 等从成功变失败；仅 `530b157_1`、`23cf851_2` 等少数改善。
- 结论：**全局静态加规则会干扰模型，不能作为外化方案**；帮助必须状态局部/按需触发。已实现 `RecoveryHook` 动态 hook（只在 401/422/NameError/重复错误后向 observation 注入 note），并排队 dev_sel 30 题对照（1963528）。
- H0 的 dev_val 27 题 rollout（同一 1963510 extra split）完成：**TGC=0.481（13/27）、SGC=0.333**，14 个失败、全部 `completed`，足够 P2/P1 使用（`runs/g1_eval_4b_devval`）。
- 自动化链：H0+ → 动态 hook(1963528) → P2 四臂(1963542) → P1 10 状态(1963543, 自动导出+混合) → round1 SFT(1963544) → dev_sel 评测(1963545)。
- 动态 hook 全量最终：**`tgc=0.367`、`tgc_loaded=0.393`、`sgc=0.20`**（28/30 有效，2 条因旧 max_tokens=3000 超限），显著低于 H0 的 0.533/0.30。带 note 的任务成功率明显更低；`4fab96f_3`、`396c5a2_2/_3`、`6c2c621_1` 等从成功变失败。
- **提示级外化正式判负**：全局规则 0.40/0.20、动态 note 0.367/0.20，均低于 H0 0.533/0.30。文本帮助会干扰模型；外化必须走结构性组件（真正改变动作/观测格式），或者回到模型侧的单步修复 + 加权 SFT。已把 `MSH_VLLM_MAX_TOKENS` 默认改为 512 避免 40k 附近超限。
- P2 四臂 **1963542 已启动**（msh/L0/L4/random，dev_val 前 5 个失败，$m=n=1$）；P1 10 状态、round1 SFT/评测链在后。
- P2 的 MSH 臂前 3 个状态全部修复：
  - `383cbac_1`：L4，$k^\star=22$，`incorrect_yesterday_filter`，序列 $\hat\kappa=246.7$，verifier 成功，906s。
  - `383cbac_3`：L4，$k^\star=25$，`incomplete_search`，$\hat\kappa=300.8$，成功，508s。
  - `57c3486_1`：**L2**，$k^\star=22$，`wrong_song_set`，$\hat\kappa=23.19$，成功，677s。
  - `57c3486_2`：**L1**，$k^\star=4$，`pagination_error`，$\hat\kappa=6.74$，成功，346.5s。
  - `57c3486_3`：L3 与 L4 都可修复，MSH 选 **L3**，$\hat\kappa=1.076$（L4 为 69.90），成功，554.5s。
  - **MSH 臂 5/5 修复，平均档位 2.80，平均 per-token $\hat\kappa=0.424$，平均 598.5s/状态。** 这是“最小充分帮助”的直接证据：固定 L4 需要教师动作，MSH 在 L1/L2/L3 能修时选更低档，$\hat\kappa$ 低 1–2 个数量级。
  - $\kappa_{\max}=0.5$ 路由：`missing_pagination`(0.024)、`pagination_error`(0.143)、`wrong_song_set`(0.070) → internalize；`incomplete_search`(0.890)、`incorrect_yesterday_filter`(0.995) → defer。P3 的“低 $\kappa$ 内化、高 $\kappa$ 暂缓”首次在真实修复数据上出现。
  - L0 固定臂最终 **0/5**：3 个 `unrealizable`（`missing_phone_authentication`、`uncomputed_answer`、`wrong_api_workflow`）+ 2 个 `multi_step`（`57c3486_2/_3`）。**MSH 5/5 vs 固定 L0 0/5**，直接证明“只重采样”覆盖不足，按需帮助必要。
  - L4 臂在 10:56 才开始，P2 于 11:27 到达 2h 时限：**L4 只完成 2/5**（`383cbac_1` L4 $\hat\kappa=389.7$、`383cbac_3` 316.5，均 verifier 成功；其余 3 个未跑完），random 臂未开始。需要补跑 L4/random 才能做完整公平对比。
  - 一个额外亮点：`383cbac_1` 上 MSH 选到更晚的 $k=22$（$\hat\kappa=246.7$），而固定 L4 定位到 $k=18$（$\hat\kappa=389.7$）——MSH 不仅档位更低，决定性步也更好。
- 新增 `document/experiment_protocol.md`：固定 train/dev_val/dev_sel 的用途、P2 arm 定义（H0、L0–L4、random、CausalFlow-L4、AHEAD-hint、PSP-SFT、Harness-Zero、MSH、选择信号消融）、预算与统计口径。
- 修复/对比代码：
  - `Repairer` 新增 `--selection {kappa,dependence,rarity,level}` 和 `--random-level`；`repair_demo`、`g2_repair.slurm` 已接入。
  - `scripts/p2_arms.slurm`：一个 vLLM server 顺序跑多 arm（msh/L0–L4/random/dep/rar/lev），最后用 `scripts/compare_repairs.py` 汇总修复率、档位、$\kappa$、教师 token、耗时。
  - `msh/psp.py` + `scripts/collect_psp.py`：PSP-SFT 核心（教师读失败+参考→任务级提示→学生带提示重跑→保留提示做 SFT）。
  - `msh/reviewer.py` + `scripts/collect_hz.py` + `ReactCodeAgent(reviewer=...)`：Harness-Zero 式 PASS/REPLACE reviewed 数据收集。
  - `g1_eval.slurm` 支持 `EVAL_HARNESS_JSON`；已生成 `runs/harness/h0_recovery_v1.json`（auth/param/变量/重试/提交五条失败恢复规则），用于 H0 vs H0+组件的外化对照。
- 全量 dev 失败画像：401/422 最多，另有大量 `name '*_access_token' is not defined`、`Number of requests exceeded the limit of 1000`、`list index out of range` 等；多数是单步可恢复错误，支持外化组件与 MSH 修复假设。
- GPU 资源：A6000/L20 均被占用；dev_val 27 题 rollout 曾被排到 13:22，已取消。后续改为**排队链**，有空卡即自动运行：
  - **1963510**：H0+`h0_recovery_v1` 的 dev_sel 30 题 + H0 dev_val 27 题（同一 server；dev_val 作为 P1/P2 失败集）。
  - **1963511**（afterok 1963510）：P2 首轮四臂 `msh/L0/L4/random`，dev_val 前 5 个失败，$m=n=1$，同 server，输出 `runs/p2_devval5_*`。
  - **1963514**（afterany 1963511）：P1 扩展，dev_val 前 10 个失败，MSH 单步，$m=n=1$，输出 `runs/p1_devval_10`。
- 新增 `scripts/route_compare.py`：在 P1 画像上对比全内化/全外化/随机/本文路由；P1 5 状态结果为 `wrong_final_answer → internalize`、`incorrect_payment_requests/wrong_note_parsing/unlocated → defer`。
- 新增 `scripts/mix_sft.py`：warm-start 与修复数据加权混合（用于下一轮 SFT）。
- 新增 `msh/teaching.py`：版本化教学 harness（locator/L1/L2/L3 模板可注入，默认行为不变），为 P4 的 GEPA 式模板进化提供入口。
- H0+恢复组件评测 **1963510 已于 08:18 在 A6000 运行**（dev_sel 30 题 + dev_val 27 题同 server）；其后的 P2 四臂和 P1 10 状态将自动接续。
- 新增**动态恢复 hook**（`RecoveryHook` + `ReactCodeAgent(obs_hook=...)` + `rollout --harness-json` 自动加载）：只在 401/422/NameError/重复错误出现后，把恢复 note 追加到该步 observation，而不是全局加规则。已建 `runs/harness/h0_dynamic_recovery_v1.json`，并排队 **1963528** 在 dev_sel 30 题上对照 H0+全局提示。全量测试 50 passed。
- 完整 MSH 一轮自动链（均为 A6000，前序成功后自动接）：
  - **1963510**：H0+全局提示 dev_sel 30 + dev_val 27（运行中）。
  - **1963528**：动态 hook dev_sel 30（afterok 1963510）。
  - **1963529**：P2 四臂 `msh/L0/L4/random`，dev_val 前 5 失败，$m=n=1$（afterok 1963528）。
  - **1963531**：P1 10 状态 MSH（afterany 1963529），结束后自动 `export_repairs` + `mix_sft` 生成 `data/sft/round1_mix.jsonl`。
  - **1963532**：round1 加权 SFT（afterok 1963531，1 epoch/12k）。
  - **1963533**：round1 dev_sel 30 评测（afterok 1963532）。
- `g2_repair.slurm` 已修正重复的 `--kappa-max` 并支持 `REPAIR_EXPORT_OUT`/`REPAIR_MIX_OUT`；CPU 已验证动态 hook rollout（API 学生 7 步成功，hook_spec 跨进程正常）。
- **H0+ 全局规则是负向的**：截至 18/30，配对比较（13 个共同任务）为 **H0 6/13 → H0+ 4/13**，平均 completion token **+759**；`4ec8de5_1`、`d4e9306_3`、`37a8675_1` 等从成功变失败，只有 `530b157_1`、`23cf851_2` 等少数改善。结论：**不能全局加规则**，帮助必须状态局部/按需触发；这正是 MSH 与动态 hook 的动机。
- CPU smoke：PSP 的 `287e338_1` 带提示重跑 8 步成功、提示保留在 SFT；`collect_psp`/`collect_hz` 的 meter 统计 bug 已修。迭代修复 smoke 正在跑（L0 失败、进入 L1），验证 force 路径。
- **Harness-Zero smoke 通过**（API 学生 + CPU）：`287e338_1` 7 步成功；reviewer 调用 7 次、**REPLACE 3 次**；教师 completion 7,238 tokens。reviewed SFT 记录已导出 `data/sft/hz_cpu_smoke.jsonl`，说明 `ReactCodeAgent(reviewer=...)` 的 PASS/REPLACE 钩子与数据路径可用。
- 当前未消耗额外 GPU；CPU 侧 PSP/HZ/迭代 smoke 在跑。

### 2026-12-15（P1 5 状态：单步可修复 3/5，档位 L0/L4；加权 SFT 实现）
- P1 作业 1961697 完成（5 个 train 失败，$m=n=1$）：
  - 修复 3/5：`287e338_1` **L0**（$\hat\kappa=0$）、`22cc237_3` **L4**（per-token 0.752）、`29caf6f_2` **L4**（per-token 1.241）；三者 verifier 重放均成功。
  - `2a163ab_3`、`6104387_1` 为 **multi_step**（候选反事实全部 Q=0），留作迭代修复案例。
  - **单步可修复率 3/5 = 60%**，显著高于 P1 的 30% Go/No-Go。档位分布 L0:1、L4:2，$\hat\kappa$ 与档位同向；profile 输出 `incorrect_payment_requests/wrong_final_answer/wrong_note_parsing` 三簇。
  - 用 $\kappa_{\max}=0.5$ 重算路由（CPU）：**`wrong_final_answer`（$\bar\kappa=0$）→ internalize；`incorrect_payment_requests`（0.752）、`wrong_note_parsing`（1.241）→ defer（可部署性未满足）；`unlocated`（多步）→ defer**。这是 P3 分流规则的第一个真实分布样例。
- **加权 SFT 已实现并接入训练**（方案式 (3)）：
  - `to_sft_record` 给 $k^\star$ 的 assistant 段写入 `weight=exp(-max(\kappa_{\rm per-token},0)/T_w)`；`SFTDataset` 产出 token 级 `weights`；`WeightedTrainer` 用 `(CE*weights).sum()/weights.sum()`，其余 token 权重 1。
  - **$T_w$ 校准**：P1 的 per-token $\hat\kappa$ 为 0–1.24，原默认 $T_w=0.05$ 会把 L4 权重压到 $10^{-15}$ 量级（等于丢掉修复动作）；改为 **$T_w=1.0$**，三个修复记录权重为 0.471 / 1.0 / 0.289。`export_repairs --tw` 默认已改为 1.0。
  - 已导出 `data/sft/p1_repairs_tw1.jsonl`（3 条），全量测试 49 passed。L20 排队把 1-step smoke 推到 05:12，已取消 1961880；改投 A6000 的 **1961952**：1 step 完成，`train_loss=1.7023`、3.4s，adapter 保存到 `runs/sft/weighted_smoke`，加权 Trainer 的 GPU 路径验证通过。

### 2026-12-15（G2 GPU smoke 通过：真实 LoRA + vLLM scorer 修好单步）
- G2 作业 1961643（L20，4B 3ep adapter + vLLM scorer，目标 `287e338_1`）**status=repaired**：定位 `k*=11`（`wrong_final_answer`：提交 `Stuart Carson` 而非上一步算出的 `Ava Morgan`），反事实验证 `Q=1.0`；**L0 学生重采样即修复**，$\hat\kappa=0.0$；拼接轨迹 verifier `replay_success=true`、`replay_mismatch=[]`、`help_in_history=false`；总耗时 71.4s。profile 输出 `cluster=wrong_final_answer, rep=1.0, kappa_bar=0.0, route=internalize`。
- scorer 预检返回 `logprob=-0.000303`（1 token），确认 vLLM LoRA + `/v1/completions` `prompt_logprobs` 通路正常；此前最担心的 GPU 数值环节已验证。
- 至此 G0/G1/G2 全部通过：学生、打分器、warm-start、定位、反事实、L0/L1–L3 生成与审计、$\kappa$、拼接、复验、画像与修复导出均已端到端跑通。下一步是 P1 的多失败状态描述统计，以及补加权 SFT。
- P1 描述性统计已启动（1961697，L20，4B 3ep + vLLM scorer，`runs/g1_rollout_train_sft_10scen` 前 5 个 train 失败，$m=n=1$，$\kappa_{\max}$ 仅记录不拦）。每个状态输出 status/k_star/category/level/$\hat\kappa$/verify，用于估计单步可修复率与档位分布。
- P1 前两个状态（`runs/p1_repair_5/`）：
  - `22cc237_3`（28 步、difficulty 3）：定位候选 `[8,9,24]`，前两个反事实 Q=0，`k*=24` Q=1；**L0–L3 全部失败，L4 教师动作修复**，类别 `incorrect_payment_requests`；序列 $\hat\kappa=351.89$、468 tokens、**per-token 0.752**；verifier 重放成功，675.5s。
  - `287e338_1`（12 步、difficulty 1）：`k*=11`，**L0 直接修复**，$\hat\kappa=0$，73.7s。
  - `29caf6f_2`（36 步、difficulty 2）：`k*=15`，类别 `wrong_note_parsing`；L0/L1/L2 失败，L3 审计未过被跳过，**L4 修复**；序列 $\hat\kappa=289.20$、233 tokens、**per-token 1.241**；verifier 成功，418.9s。
- 三例分别落在 L0 与 L4，说明档位选择与 $\kappa$ 确实在区分“学生自己能修”与“必须教师给动作”。P1 继续处理 `2a163ab_3`、`6104387_1`。
- `2a163ab_3`（27 步、difficulty 2）：定位候选 `[13,16,23]`，三个候选的反事实续写全部 Q=0，**status=multi_step**（不是单步可修复）。P1 目前单步可修复 **3/4 = 75%**，已远超 30% 的 Go/No-Go；该状态留作迭代修复（`repair_iterative`，$M_{\rm fix}=3$）的案例。

### 2026-12-15（G1 完整 dev_sel 30：TGC 0.533 / SGC 0.30，warm-start 通过）
- 完整 dev_sel 30 题（1961603 + 1961683 补跑，30/30 全部有效）最终：**`tgc=0.5333`（16/30，95% CI [0.30, 0.77]）、`sgc=0.300`（3/10，95% CI [0.10, 0.60]）**。平均 22.4 步、中位 21 步；27 条 `completed`、3 条 `max_steps`。
- 首轮 1961603 有 2 条因 32768 上下文配置超限（`0d8a4ee_2` 40,569 tokens；`4fab96f_1` 30,670+3,000 max_tokens）；1961683 在 40960 下只补跑这两条：`0d8a4ee_2` 成功（29 步），`4fab96f_1` 失败（31 步 completed）。说明前者是配置问题，不是模型失败。
- 全过的场景：`d4e9306` 3/3、`396c5a2` 3/3、`6c2c621` 3/3，共 3 个；`4ec8de5` 2/3、`37a8675` 1/3、`530b157`/`0d8a4ee`/`3ab5b8b` 0/3。
- 失败主体仍是 `completed` 近失，仅 3 条 40 步 max_steps；失败类型以 422/401 与答案细节错为主。warm-start 显著超过方案 §7.2 的 15–30% 目标。
- 据此 G1 验收通过，进入 G2：1961643 已启动，scorer 预检返回 `logprob=-0.000303`（1 token），LoRA + `prompt_logprobs` 通路正常。

### 2026-12-14（G1 warm-start 通过：4B/12k/3ep dev 4/10）
- 4B-Instruct + 221 条教师成功轨迹 + 12k 头尾截断 + 3 epochs（1961303，L20，70.4 分钟，最终 `train_loss≈0.53`）完成；1ep/2ep/3ep adapter 均已保存（`runs/sft/warmstart_4b_clean_{1,2,3}ep_12k`）。
- dev_sel 分层轮换 10 题评测（`runs/g1_eval_4b_clean3_10scen`）：**4 成功 / 6 失败，`tgc_loaded=0.4`，`sgc_evaluated=0.4`**。成功：`d4e9306_3`（12 步）、`4ec8de5_2`（15 步）、`6c2c621_2`（27 步）、`23cf851_1`（19 步）。失败：`530b157_1`（22 步，金额 \$541 vs \$54）、`0d8a4ee_1`（30 步，5 项测试部分失败）、`3ab5b8b_3`（25 步）、`37a8675_2`（36 步）、`396c5a2_3`（14 步）、`4fab96f_1`（36 步）；**全部 `stop=completed`，没有 `max_steps`**。
- 结论：warm-start 达到并超过方案 §7.2 的 15–30% 目标；失败模式从 8B 的“崩溃/伪造”转为“完成流程但细节错”，正是 MSH 单步修复的目标分布。已提交完整 dev_sel 30 题评测（1961603）以得到稳定 TGC/SGC，并提交 G2 smoke（1961643，目标 `287e338_1`，依赖 1961603）。
- train 10 题（同 3ep adapter，1 场景 1 题轮换）最终 **2 成功 / 8 失败**（成功 `27e1026_2`、`afc0fce_3`），与 dev 的 4/10 接近，说明模型没有简单记忆训练题。train 失败全部 `completed`，是新鲜的学生近失；`287e338_1`（12 步，difficulty 1）在打印 `Ava Morgan` 后提交 `Stuart Carson`，`692c77d_2`（24 步，difficulty 2）被定位到 `step 12 hardcoded_partial_list`（只硬编码前 5 个 song ID）。G2 smoke 用前者（短、清晰），P1 可用后者检验帮助阶梯。
- 1961416 完成（dev 10 + train 10），完整 dev_sel 30 题 **1961603** 已于 23:45 启动；G2 1961643（目标 `287e338_1`，LoRA + vLLM scorer）依赖它，随后自动运行。
- G2 目标的定位器预检查（CPU）：`287e338_1`（“Name the artist most recommended to me on Spotify”）只返回一个候选 **step 11 `wrong_final_answer`**，替换动作为 `complete_task(answer=artist_counts.most_common(1)[0][0])`。前一步输出明确是 `[["Ava Morgan", 3]]`，学生却提交 `Stuart Carson`；这是最干净的单步错误，适合验证 L0/L1/L2 与 vLLM scorer。
- 失败类型统计（dev 6 + train 8 条失败轨迹的学生步）：422 共 24 次、401 共 8 次，另有少量 `name 'venmo_access_token' is not defined`、`list indices must be ...`、`'artist_ids'` 等。绝大多数是单步 API 契约/认证错误，符合 MSH“帮助让修复可达”的假设。

### 2026-12-14（修正早期评测的场景偏置：按场景分层采样）
- 发现 `EVAL_N=3` 取的是 `splits_manifest.json` 的前 3 题（`530b157_1/2/3`），属于**同一个场景**，三题高度相关；此前所有 `0/3` 只能说明该场景失败，不能代表 dev_sel。
- `scripts/rollout.py` 新增可选 `--per-scenario k`（默认 0，保持原行为），`select_ids()` 按场景前缀分层抽样；`g1_eval.slurm` 新增 `EVAL_PER_SCENARIO`。新增单测 `tests/test_rollout_select.py`，3 passed。
- 后续 dev 决策评测改为 `EVAL_N=10 EVAL_PER_SCENARIO=1`（10 个场景各 1 题），减少场景相关性；最终报告仍用完整 dev_sel 30 题。
- 同步修正子集评测的统计口径：原 `sgc` 把未跑任务当失败，10 题子集下恒为 0；`evaluate.py` 新增 `sgc_evaluated` 与 `n_scenarios_evaluated`（只统计实际跑过的场景），bootstrap 也只在已跑任务上重采样，原 `sgc` 保留为完整 split 口径。已加单测。
- 发现一个待消融的回归：**同一 adapter（`warmstart_combined_8192`）、同一题 `530b157_1`**，停止串修复前成功（30 步、35k completion），修复后失败（34/40 步、2.5k completion）。可能“闭合 fence 立即停止”削掉了模型自纠错所需的长续写，也可能只是单题波动。为可消融，`VLLMStudent` 的停止串改为可由 `MSH_VLLM_STOP` 覆盖（默认不变，`||` 分隔），并加单测；等 4B 12k 评测后若仍差，再用同 adapter/同题做短停止 vs 长续写对照。
- 明确 G2/P1 的数据约束：`reference_solution()` 只对 train/dev_val 开放，dev_sel 参考解关闭。因此修复实验必须用 **train 失败轨迹**，不能用 dev_sel 失败轨迹。评测作业 1961416 已在同一 vLLM 服务内追加 10 个 train 任务（`EVAL_EXTRA_SPLIT=train`，每场景 1 题），产出 `runs/g1_rollout_train_sft_10scen` 作为 G2 的候选失败集；时限 60 分钟。
- 进一步修正早期评测的任务序号偏置：`--per-scenario 1` 原先总取每个场景的 `_1`，而 AppWorld `_1` 通常更简单（`530b157_1` 旧 adapter 能解、`_2/_3` 不能）。`select_ids()` 新增 `--rotate-tasks`，按场景轮换 `_1/_2/_3`；10 题 dev 子集变为 `530b157_1, 4ec8de5_2, d4e9306_3, ...`，覆盖三种序号。评测作业相应重提为 **1961416**（dev_sel + train 均开启轮换）。
- 另：8B 在 `530b157_1` 的失败根因是登录时把提示中给出的电话号码 `4886643554` 写成 `+14886643554`，随后没有改回正确格式；这属于**单步可修复**的典型样例（L1/L2 可指出“用户名必须与任务中电话号码完全一致”），说明 warm-start 后仍有大量此类可修复失败，符合 MSH 的研究设定。
- 已在 CPU 上单独验证教师定位器（目标 `22cc237_2`，train，30 步耗尽）：返回 1 个候选 `step 29`，类别 `missing_task_completion`，替换动作包含 `complete_task`。说明 `LOCATOR_PROMPT`、JSON 解析和当前教师直连均正常。不过该失败“只差收尾”，作为 G2 smoke 过于简单；正式 smoke 优先选学生 train rollout 中 `stop_reason=completed` 但 verifier 失败的轨迹，以检验真正的错误步定位。
- **CPU 端到端修复 smoke 通过**（API 学生 + `--scorer none` + `--fixed-level 0`，零 GPU）：`22cc237_2` 定位器返回候选 `[9, 22]`，选 `k*=9`（`incomplete_note_parsing`：只打印原始 note，未解析每行份额）；翻转后学生无帮助续写 `Q=1.0`，L0 接受，拼接轨迹经 verifier 重放 `replay_success=true`、`replay_mismatch=[]`、`help_in_history=false`，总耗时 338.8s。产物在 `runs/g2_api_cpu_smoke/`。说明定位→反事实→L0→拼接→复验链路可用，剩余待验的是 vLLM 打分器与 LoRA 学生。
- 教师单次定位耗时约 2 分钟（122.6s 定位到候选，200.6s 完成反事实验证），`ChatModel` 默认超时已从 180s 提到 300s，避免长定位被误判超时。
- 第二个定位器检查（`82e2fac_3`，train，19 步 completed 但 verifier 失败，题目是“album library 中最常播放的歌”）返回 3 个候选，最早为 **step 8 `wrong_library_source`**（错误地从 liked songs 取数，而非 album library），后续 step 15/18 为同源错误与提前提交。说明定位器对“已完成但答案错”的失败也能找到早期决定性步，且替换动作只用学生已见信息。正在另做一次真实教师的 L1–L3 生成 + 泄漏审计 smoke。
- **L1–L3 真实生成 + 审计通过**：同一题的另一次定位返回 `[(6, wrong_data_source), (8, invalid_parameter), (16, wrong_scope)]`；L1（静态失败提示）、L2（指出忽略 album library 约束）、L3（指向 album library + 分页 + play_count）均 `audit_ok=True`，无泄漏。两次定位的候选步不同（教师非确定性），后续 P1 需统计重复定位一致率，或固定温度为 0 做对照；不影响当前 G2 链路。
- **修复轨迹 → 加权 SFT 导出通过**：`scripts.export_repairs --src runs/g2_api_cpu_smoke` 产出 1 条 `data/sft/repair_cpu_smoke.jsonl`，`weight=1.0`（L0，$\kappa=0$）、28 个 assistant 段、历史中无帮助文本（`to_sft_record` 已删除帮助）。G2 的“修复→训练数据”后半段也已打通，剩余是真实 LoRA + vLLM scorer 的数值验证。
- **已知缺口（进入 P2 前必须补）**：`train_sft.py` 目前**没有使用** `record["weight"]`，而方案式 (3) 要求对修复动作 $a^\star$ 按 $w=\exp(-\max(\bar\kappa,0)/T_w)$ 加权、其余 token 权重为 1。warm-start 数据权重全为 1，不影响当前训练；但 MSH 的 token 级加权 SFT 尚未实现。计划在 G2 后用自定义 loss/`Trainer` 补上，并把 $T_w$ 纳入 P1 校准（当前导出默认 $T_w=0.05$ 只是占位）。
- 同时检查 8B clean 的失败轨迹：模型后段出现语言退化并伪造假设后 `complete_task`，确认是任务闭环/规划能力问题，不是格式问题；在更广的 10 场景评测前不扩大结论。
- 曾提交 1961335（8B clean 的 10 场景诊断评测），但 A6000 预计 00:57 才有资源，等待成本高于诊断价值，已取消；正式评测留到 4B 12k 训练结束、用 L20 资源时进行。

### 2026-12-15（warm-start 达标：纯 H0 的 dev_sel 30 题 TGC 0.533）
- 4B-Instruct clean 221 条、3 epochs、12288 的 SFT 作业 **1961303** 于 23:30 完成：84 步、1h10m、`train_loss=0.533`，adapter 保存到 `runs/sft/warmstart_4b_clean_3ep_12k`（含 checkpoint-56/84）。
- **纯 H0** 的完整 dev_sel 30 题（1961603 + 1961683 补跑）：**TGC 0.533（16/30，95% CI [0.30, 0.77]）、SGC 0.300（3/10）**；平均 22.4 步，27 completed、3 max_steps。这是 warm-start 的正式验收结果。
- 评测作业 **1963510**（A6000、同一 adapter）的第一段是 **H0+ 全局恢复规则**，不是纯 H0：dev_sel 30 题 TGC 0.400（12/30）、SGC 0.200；同作业的 dev_val 27 题是纯 H0，TGC 0.481（13/27）、SGC 0.333。H0+ 的 0.40 低于纯 H0 的 0.533，已作为“全局静态规则有害”的负结果记录。
- 这是从 8B/8192 的 0/3 到 4B/12288/head+tail 的质变，显著超过实施方案 §1.5 的 15–30% 目标；说明成功轨迹的“收尾”监督是关键。
- 另一条同 adapter 的 dev_sel 30 复评 **1963528**（动态 RecoveryHook）正在 A6000 上运行；后续依赖链 `1963542 p2-arms → 1963543 g2-repair → 1963544 g1-sft → 1963545 g1-eval`，不重复提交。
- 下一步：用该 adapter 跑 G2 MSH 单条失败轨迹修复 smoke（已在 1961643 通过），随后进入 P2 帮助阶梯/选择信号对照与首轮加权 SFT。

### 2026-12-14（定位到 warm-start 关键缺陷：训练截断切掉收尾）
- 8B clean 1 epoch 评测 1961238（L20，3 题）结果 **0/3**：三题均 31–37 步 completed，completion 2.7k–4.3k tokens，但 verifier 全失败。轨迹显示模型会在结束时直接“假设”已完成并 `complete_task(answer=...)`，例如第 35 步只剩注释与乱码、执行成功，随即提交；不是格式问题，是没学会任务闭环。
- 根因排查：统计 221 条 clean 数据的渲染长度，**中位数 10,259 tokens，p75=12,594，77% 训练样本超过 8192**；而 `train_sft.py` 原先用 `ids[:max_length]` 做**头部截断**，把成功轨迹末尾的 `complete_task` 与收尾动作切掉，模型只被监督到任务中段。这能直接解释“会做中间步骤、不会收尾”。
- 修复：`train_sft.py` 增加 `_truncate_head_tail`，保留至多 4096 token 的头部（system + 任务指令）和剩余预算的尾部（成功收尾），默认上下文相应提高到 12288。已验证标签仍覆盖尾部（5 条抽样尾 2048 token 内标签 532–1060 个）。
- 因此取消尚在排队的 8192/3ep 作业 1961297（未消耗 GPU），改提交 **1961303**：4B-Instruct + clean 221 条 + 3 epochs + 12288，L20，输出 `runs/sft/warmstart_4b_clean_3ep_12k`。训练完成后评 dev_sel 3 题，重点看是否出现正常收尾。
- 备份实验：8B + **保留规划文本**的 221 条数据已导出（`warmstart_train_combined3_plan.jsonl`，标签中位 1048），训练 **1961310** 排在 A6000 00:57；若 1961303 的 4B 12k 评测已解决收尾问题，就取消它。
- 后续核查发现 `clean` 与 `plan` 两份 221 条数据只有 **1 条**轨迹不同（`d0b1f43_3` 的规划文本），其余完全一致；1961310 等价于已评 0/3 的 8B clean 1ep/8192，无信息增量，已于 22:44 取消（已启动约 10 分钟，止损）。

### 2026-12-14（8B 干净数据训练完成）
- 8B 训练 1961114 完成：26m00s、28 step、`train_loss=0.6429`；adapter 167M 保存到 `runs/sft/warmstart_8b_clean_8192`（含 `checkpoint-28`）。
- 提交 8B dev_sel 3 题评测 **1961221**（8B base + adapter、bf16/FlashAttention、40960 上下文）；排队等 A6000。结果决定是否扩 10 题或继续扩数据。

### 2026-12-14（8B 模板兼容 + 干净数据重训）
- 8B 首次训练 1961059 失败：`SFTDataset` 按完整 assistant 文本在渲染结果中查找，但 Qwen3-8B 模板会把 `</think>` 前的文本移入 reasoning block，导致 `<soapnote>` 记录找不到。已修复：按 `</think>` 后可见内容对齐，失败时退化为代码块，最坏跳过该段。
- `export_sft.py` 已加入 `sanitize_assistant`（移除 `<soapnote>`/`</think>` 痕迹），重导出干净数据 `warmstart_train_combined3_clean.jsonl`（221 条，0 残留标记、0 构造错误，标签中位 722、最少 211）。
- 重新提交 8B 训练 **1961114**（8192、1 epoch、A6000），排队；如果 8192 OOM 则降 6144。

### 2026-12-14（Qwen3-8B 下载完成并提交训练）
- Qwen3-8B 完整下载到 `model/Qwen3-8B`：16G、5 个分片、index total 16,381,470,720；config 为 Qwen3ForCausalLM、bfloat16、max_position_embeddings 40960。
- 提交 8B 训练作业 **1961059**：221 条合并数据、8192 上下文、1 epoch、LoRA、A6000，输出 `runs/sft/warmstart_8b_combined3_8192`；排队等待 GPU。若 8192 OOM 则降 6144。
- 脚本已支持 `SFT_MODEL` / `EVAL_BASE_MODEL` 切换 4B/8B。

### 2026-12-14（train 诊断 1/3：4B 容量不足）
- train 前 3 题（同 8192 adapter、新停止串）：**1/3 成功**（82e2fac_2，10 步），另两题 40 步/19 步失败；`tgc_loaded=0.333`。
- 结合 dev_sel 0/10 与 API 9/10：4B 连 train 任务都不能稳定学会，问题不是单纯 dev 泛化，而是 SFT 数据/容量不足（4B + 145/221 条 + 1 epoch）。
- Qwen3-8B 后台下载约 7.6G/16G；下载完成后用 8B + 221 条（必要时 code-only loss）重训，再评 3/10 题。

### 2026-12-14（停止串修复生效；模型仍循环）
- 修正后 1 题验证 1960776：40 步仅 **2,486 completion tokens（约 62/步）**，每步都有代码；之前约 1.2k/步、40 步约 35k。停止串问题解决。
- 但任务仍失败：模型在 `530b157_1` 上反复 `phone.login`/查文档，40 步耗尽；不是格式或输出长度问题，而是规划/任务约束没学会。API 强学生在同样 10 题 9/10，确认题目可解。
- 提交 train 前 3 题诊断 **1960824**（同 8192 adapter、新停止串），判断是“SFT 欠拟合”还是“dev 泛化差”；排队等 A6000。
- 同时后台下载 **Qwen3-8B** 到 `model/Qwen3-8B`（方案 backup），若 4B 容量不足可直接换学生。

### 2026-12-14（停止串修正：只保留闭合 fence）
- 新停止串第一次验证 1960654：`"\n```"` 会匹配“思考文本换行 + 开头 fence”，在代码块开始前就停止，前几步 code 为空，40 步全部无代码、失败。
- 修正：只保留 `"```\n"`（闭合 fence）和 `"\nOutput:"`；开头 fence 通常是 ` ```python\n`，不会误触发。
- 重新提交 1 题验证 **1960776**（A6000、8192 adapter），排队；目标：每步都有 code、动作长度明显下降。

### 2026-12-14（API 10 题参照 9/10；新停止串验证运行）
- 强 API 学生在 dev_sel 前 10 题：**9/10 成功，tgc_loaded=0.9，sgc=0.2**（18 步中位，~1 分钟/题），确认题目可解，Qwen 的 0/6 是模型能力/行为问题。
- 新停止串的 1 题验证 1960654 已提前在 A6000 运行：LoRA 8192 adapter，server healthy 35s，单请求生成约 23 tok/s，已连续多步；等待是否成功及动作长度。

### 2026-12-14（code-only 数据备份）
- 导出只监督代码块的 221 条数据：`data/sft/warmstart_train_combined3_code.jsonl`（r0 70 + r1 75 + r2 76）。
- 用途：如果停止串修复后模型仍生成过长/跑偏，下一轮用 code-only loss 训练，避免模仿长思考文本。
- 1 题新停止串验证 1960654 仍在 A6000 排队（预估 21:56）；L20 备选已取消。

### 2026-12-14（发现停止条件问题：动作生成过长）
- 10 题评测 1960329 在 6/10 完成时全部失败，动作平均约 1.2k completion tokens/步；API 学生只有 80–320 tokens/步。根因判断：Qwen 不会输出 API 学生的 `\nOutput:` 停止串，导致每个动作一直生成到 3000 tokens，既慢又容易跑偏。
- 修改 `msh/students.py` 的 `VLLMStudent`：停止串增加代码块结束 `"```\n"`、`"\n```"`（`extract_code` 的 `PARTIAL_CODE` 可处理缺少闭合 fence 的情况），避免无意义续写。
- 已提交 1 题验证作业 **1960654**（A6000、8192 adapter、新停止串），当前排队；若动作长度显著下降且成功，再扩大评测。

### 2026-12-14（10 题 dev_sel 评测启动）
- 10 题评测 1960329 已提前在 A6000 启动（8 workers、LoRA 8192 adapter、bf16/FlashAttention、1.5 小时）；覆盖 530b157/4ec8de5/d4e9306 三个完整场景 + 0d8a4ee 一题，可同时估计 TGC 与 SGC。
- 同时把 `scripts/g2_repair.slurm` 适配为 LoRA 学生：支持 `SFT_ADAPTER`，服务名切到 `qwen3-4b-msh-sft`，`repair_demo` 的采样与 `VLLMScorer` 都使用同一 adapter；10 题结果出来后可直接跑 G2 单条轨迹 smoke。

### 2026-12-14（8192 评测 1/3，扩大 dev_sel 评测）
- 8192 全上下文 adapter 的 3 题评测 1960188：**`tgc_loaded=1/3`（33.3%）**，`sgc=0`（同场景 3 题未全对）；成功题 30 步 completed，失败题 23 步 completed 但 verifier 失败。
- 与旧 6144 版 0/3 相比有改善，说明**截断假设部分成立**；3 题样本太小，不能作为 P1 结论。
- 提交 **10 题 dev_sel** 评测 1960329（覆盖 530b157/4ec8de5/d4e9306 三个完整场景 + 0d8a4ee 一题），A6000、8 workers、1.5 小时、8192 adapter；排队等待 GPU。
- 数据备用：第三种子 76 条已合并为 221 条（`warmstart_train_combined3.jsonl`），若 10 题估计仍低可继续扩数据/换 8B。

### 2026-12-14（第三种子数据：221 条）
- API train seed 102：90 题，76 成功；导出 `data/sft/warmstart_train_r2.jsonl`（76 条）。
- 与 145 条合并为 `data/sft/warmstart_train_combined3.jsonl`（**221 条**），作为下一轮训练备用。
- 8192 全上下文 adapter 评测 1960188 运行中（A6000、3 题），监视器等待 TGC。

### 2026-12-14（8192 全上下文 warm-start 完成）
- A6000 作业 1960077 完成：145 条、`max_length=8192`、1 epoch、19 step、11m49s；loss 0.8197 → 0.5647 → 0.5135，最终 `train_loss=0.6137`；adapter 保存到 `runs/sft/warmstart_combined_8192`。
- 提交同 3 题评测 **1960188**（A6000、LoRA、bf16/FlashAttention），排队等 GPU；结果用于判断 6144 截断是否是主因。

### 2026-12-14（合并数据评测仍 0/2，转向 8192 全上下文）
- 合并 adapter 评测 1959907：前两题 `530b157_1`（40 步 max_steps）与 `530b157_3`（23 步 completed）仍失败；第三题取消。模型在最后一题用错 `send_text_message` 参数名（`to_phone`），说明 API 细节没有学会；合并版生成更啰嗦（23 步约 25k completion tokens），且 loss 更低但行为更差。
- API 参照仍为 3/3，任务可解。当前最可疑的原因是 **6144 截断**：初始上下文约 4–6k，轨迹后段（精确动作、`complete_task`）被截掉，模型只学到前段探索。
- 提交 A6000 作业 **1960077**：145 条、`max_length=8192`、1 epoch、LoRA，输出 `runs/sft/warmstart_combined_8192`；排队等待 A6000。若 8192 仍 0/3，下一步扩大数据/换 Qwen3-8B，而不是继续在 70/145 条上重复。

### 2026-12-14（合并数据 warm-start 完成）
- 145 条合并数据训练 1959516 完成：19 个 optimizer step、44m11s；分段 loss 0.8413 → 0.5814 → 0.5543，最终 `train_loss=0.6443`（低于 70 条版的 0.7363）；adapter 保存到 `runs/sft/warmstart_combined_1ep`（142M，含 `checkpoint-19`）。
- 提交同 3 题评测作业 **1959907**（A6000、LoRA、bf16/FlashAttention、40960 上下文），排队等待 GPU；结果将直接对比旧 warm-start 的 0/3。

### 2026-12-14（扩大 warm-start 数据：145 条）
- 第二种子 API 轨迹：train 90 题、seed 101、8 workers，75 成功 / 15 失败；导出 `data/sft/warmstart_train_r1.jsonl`（75 条）。
- 与第一版 70 条合并为 `data/sft/warmstart_train_combined.jsonl`（**145 条**）。
- 3-epoch/70 条作业 1959427 在 6/27 step 时取消（重复同 70 条收益有限），改跑合并数据 1 epoch：作业 **1959516**（V100、145 条、约 19 个 optimizer step、6144 上下文），输出 `runs/sft/warmstart_combined_1ep`。

### 2026-12-14（G1 首轮评测：warm-start 0/3，API 参照 3/3）
- A6000 评测 1959329（LoRA、dev_sel 3 题）：`tgc_loaded=0/3`，两条 `completed` 但 verifier 失败、一条 `max_steps`；步数 22/29/40，模型确实在查 API/写代码，不是格式或 LoRA 加载问题。
- 同一 3 题用强 API 学生（deepseek-v4-flash）跑参照：**3/3 成功**，20–24 步；说明任务可解，Qwen3-4B warm-start 目前太弱。
- 诊断：第一版 warm-start 只训练 1 epoch、9 个 optimizer step（70 条轨迹、6144 上下文），明显欠拟合；`train_loss=0.7363` 下降但不足以学会任务约束。
- 下一步：V100 上 3 epochs（6144、grad_accum=8）重训，输出 `runs/sft/warmstart_r0_6144_3ep`；若仍 0/3，再扩大 warm-start 数据（教师轨迹/更多 train 任务）或提高 LoRA rank。A6000 当前又满，先排队/用 V100。

### 2026-12-14（A6000 G1 评测运行）
- V100 V1 + `TRITON_ATTN` 测试也回退到 V0，确认 V100 无法通过换后端提高吞吐；V100 测试已取消。
- A6000 评测作业 **1959329 已开始运行**（17:03，gpu24，比 19:49 的预估早）：LoRA 已加载，bf16、`max_model_len=40960`、chunked prefill。等待 3 题 `dev_sel` rollout 与 TGC/SGC。

### 2026-12-14（V100 推理吞吐不可用，G1 评测改 A6000）
- G1 评测 1959290 在 V100 上成功加载 LoRA，但 vLLM V0 + XFORMERS 的生成吞吐只有约 0.3–0.4 token/s（3 个并发请求），40 步 AppWorld rollout 无法在 30 分钟内完成；已取消。
- 结论：**V100 只用于训练**；推理/rollout 必须用 A6000/L20 的 bf16 + V1 FlashAttention。V100 训练（6144 上下文）约 145s/optimizer step，仍可接受。
- 提交 A6000 G1 评测作业 **1959329**（`dev_sel` 3 题、LoRA、bf16/FlashAttention、40960 上下文），排队等待 GPU；启动后检查 TGC/SGC。

### 2026-12-14（全量 warm-start 完成 + G1 评测启动）
- 作业 1959152（6144、V100）完成：总耗时 21m52s，9 个 optimizer step；`train_loss=0.7363`；adapter 142M 保存到 `runs/sft/warmstart_r0_6144`（含 `checkpoint-9`）。
- 提交 G1 评测作业 **1959290**：V100 + vLLM LoRA 服务、`dev_sel` 前 3 题、`max_model_len=32768`、`gpu_memory_utilization=0.70`、关闭 chunked prefill。重点确认 LoRA 加载、rollout 与 TGC/SGC 输出。

### 2026-12-14（全量 warm-start：8192 OOM，改 6144）
- 作业 1959143（8192 上下文）在第一个 optimizer step 的 backward OOM：需要额外 4.64 GiB，只剩 4.37 GiB；PyTorch 还预留了 8.6 GiB 未分配。
- 监督 token 统计：`max_length=3072` 时中位 1（不可用）；4096 中位 80.5、最少 32；5120 中位 116；6144 中位 314.5、最少 87。选择 **6144**。
- 重新提交作业 **1959152**（V100、6144、grad_accum=8、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），运行中；状态/日志监视器跟踪 OOM 与 `train_loss`/adapter。

### 2026-12-14（G1 4 步 SFT smoke 通过）
- V100 作业 1959139 完成：4B LoRA 可训练参数 33,030,144（0.8145%），`max_length=2048`、4 步训练 25.0s、`train_loss=1.9007`，adapter 保存到 `runs/sft/v100_smoke`。
- 立即提交全量 warm-start：作业 **1959143**（V100、1 小时、70 条 train 成功轨迹、`max_length=8192`、`grad_accum=8`、输出 `runs/sft/warmstart_r0`）。已挂状态/日志监视器，重点看 8192 上下文是否 OOM。

### 2026-12-14（G0 通过）
- V100 作业 1959097 完成（2m42s）：`/health` 200；chat 生成 `print("hello")`；`VLLMScorer` 返回 `logprob=-15.18750727174119`、4 tokens、有限值；`/v1/completions` 200。
- 结论：本地 Qwen3-4B 学生与 vLLM `prompt_logprobs` 打分链路打通。V100 配置固定为 fp16 + XFORMERS、`gpu_memory_utilization=0.70`、`max_model_len=32768`、关闭 chunked prefill。
- 立即进入 G1：提交 4 步 LoRA-SFT smoke（作业 1959139，V100，`SFT_LIMIT=8`、`SFT_MAX_STEPS=4`、`SFT_MAX_LENGTH=2048`、`grad_accum=1`）。

### 2026-12-14（G0：V100 作业 1959097 运行中）
- 1959097 已在 gpu18 运行（30 分钟窗口），配置为 fp16 + XFORMERS、`gpu_memory_utilization=0.70`、`max_model_len=32768`、关闭 chunked prefill。
- 状态与日志监视器均在跟踪；服务器启动后先看 `/health`，再看 chat 生成与 `prompt_logprobs` 是否返回。

### 2026-12-14（G0：V100 参数修正与重提）
- 1959094 失败于参数写法：`--enable-chunked-prefill` 是布尔开关，不接受 `=False`。已改为在 `MSH_VLLM_CHUNKED_PREFILL=0` 时传 `--no-enable-chunked-prefill`。
- 重新提交 V100 作业 **1959097**：`gpu_memory_utilization=0.70`、`max_model_len=32768`、关闭 chunked prefill、fp16 + XFORMERS、30 分钟。已挂状态与日志监视器。

### 2026-12-14（G0：V100 OOM 诊断与重试）
- V100 上 vLLM 服务与模型加载正常，但首次 chat 请求在 `PagedAttention.forward_prefix` 的 Triton kernel 报 `CUDA out of memory`。原因是 `gpu_memory_utilization=0.90` 把 28.56GB 都预留给权重+KV cache，留给 kernel 临时内存不足。
- 处理：V100 重试改为 `gpu_memory_utilization=0.70`、`max_model_len=32768`、`--enable-chunked-prefill=False`；作业 1959094（30 分钟）运行中，监视器跟踪启动/结果/报错。
- 同时把 `gpu_memory_utilization`、`max_model_len`、chunked prefill 做成环境变量，后续 A6000/L20 仍用 0.90/40960，V100 用 0.70/32768。

### 2026-12-14（G1 训练脚本在 vLLM 环境验证）
- 在 `MSH/envs/vllm`（transformers 4.57.6 + peft 0.22.0 + torch 2.8 cu128）用 Qwen3-0.6B 跑 1 步 CPU LoRA-SFT smoke：loss 8.2966，adapter 正常保存到 `runs/sft_vllm_env_cpu_smoke`。
- PEFT 提示 transformers <5.6 将在 v1.0 移除支持；当前 vLLM 必须用 4.57.6，暂不升级，后续若 peft 不兼容再评估。
- G0 备选作业 1959064（A6000，预计 19:29）与 1959069（V100，30 分钟）均在排队；监视器会在先运行者出现时取消另一个。

### 2026-12-14（G0：transformers 固定与重提）
- 发现装 peft/accelerate 时 pip 把 transformers 升回 5.27.1（vLLM 只要求 `>=4.55.2`，无上限），导致 `keras_nlp` 后端错误。已重新固定 `transformers==4.57.6`、`tokenizers==0.22.2`，卸载 `kernels`；`pip check` 通过，`import vllm` 正常。
- 重新提交 A6000 G0 smoke，作业 **1959064**（1 卡、15 分钟、bf16、FlashAttention、离线模式），并已挂 30 分钟状态监视器；排队/运行/结束都会实时报告。
- 以后不得在该环境随意 `pip install`；需要装包时先确认不会升级 transformers。

### 2026-12-14（G0：A6000 生成成功，离线 tokenizer 修复）
- A6000 bf16 + V1 + FlashAttention 启动成功：模型加载 9.7s、KV cache 33.64 GiB、`/health` 200、`POST /v1/chat/completions` 返回 200。Qwen3-4B 生成链路已验证。
- 发现并修复离线环境问题：`VLLMScorer` / `ActionScorer` / `train_sft.py` 的 `from_pretrained` 未加 `local_files_only=True`，在 `huggingface.co` 不通时会卡在网络等待。已全部改为本地加载；所有 Slurm 脚本增加 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。
- 新增 `tests/test_vllm_scorer_parse.py`（不依赖 GPU 的 `prompt_logprobs` 解析测试）。当前 CPU 测试 **35 passed, 2 skipped**。
- 重新提交 A6000 G0 smoke（作业 1958863），当前 GPU 队列全满，作业排队（不计费）。G0 只差 `prompt_logprobs` 打分结果。

### 2026-12-14（SFT 数据长度校验）
- 70 条 warm-start 记录在 vLLM 环境（transformers 4.57.1）下可正确构造 `input_ids/labels`。
- 长度统计：`max_length=8192` 时输入中位 8192、监督 token 中位 736、最少 282；`12288` 时监督中位 1148；完整记录最长 19342。第一版 warm-start 用 8192（A6000 可考虑 12288），不会出现“只有 1 个监督 token”的记录。
- `scripts/train_sft.py` 的 1 步 CPU smoke 已在 Qwen3-0.6B 上通过（loss 8.297，adapter 正常保存）。

### 2026-12-14（G0：V100 服务启动成功，首次请求编译超时）
- V100（gpu11）单卡 fp16 + XFORMERS 成功启动 vLLM 0.10.2：模型加载 21s（7.61 GiB），KV cache 19.47 GiB，`max_model_len=40960`；API server `/health` 200，`Application startup complete`。
- 首次 chat 请求触发 Triton/ptxas 的 `sm_70` kernel 编译（`ptxas` 占用单核 90%+，GPU 利用率 0%），15 分钟作业在编译完成前到期，因此 `scripts.smoke_vllm.py` 未输出结果。这是 V100 特有的首次编译成本，不是链路错误；Triton 缓存在 `MSH/envs/home/.triton`。
- 为避开 V100 首次编译，改提交 `gpu-A6000` 的 bf16 + FlashAttention（V1 引擎）G0 smoke，作业 1958830；当前 GPU 队列全满，作业排队（不计费）。
- 结论：vLLM 环境与 Qwen3-4B 加载已验证；剩下的只是首次请求的编译/可用 GPU 问题。

### 2026-12-14（G0 代码补齐 + GPU 排队）
- 新增/补齐：`msh/harness.py`（部署 harness 组件）、`msh/routing.py`（全部内化/外化、随机、fault-side、COVE 路由接口）、`scripts/export_repairs.py`（MSH 修复轨迹导出，按 $\bar\kappa$ 加权）、`scripts/g1_eval.slurm`、`scripts/g2_repair.slurm`。
- `msh/repair.py` 支持 `fixed_level`（固定档位 baseline）与 `repair_iterative`；`msh/profile.py` 已补 Rep/Cov、外化收益 CI、组件、保留率、历史。
- CPU 测试：**34 passed, 2 skipped**（vLLM live tests 跳过）。
- vLLM 环境已可用：vLLM 0.10.2、torch 2.8.0+cu128、transformers 4.57.1、tokenizers 0.22.2；`pip check` 通过。**V100 不可用**（vLLM 要求 compute capability $\ge 8.0$），只能用 A6000/L20/gpuB。
- G0 smoke 最终改为 `gpu_v100` 单卡、15 分钟、`float16` + `XFORMERS`（作业 1958807），因为 A6000/L20 当时被占满、V100 可用且成本更低。`miggpuB` 实测暴露整张 H100 而非隔离的 40GB 切片，已取消以免浪费整卡算力。

### 2026-12-14（G0：vLLM 环境与首次 smoke）
- 建立 `MSH/envs/vllm`：Python 3.11.18、torch 2.8.0+cu128、vLLM 0.10.2、peft 0.22.0、accelerate 1.16.0。
- 安装中遇到镜像限速：pip 对大 wheel 只有 40–135 KB/s。改用直链下载并结合预装 torch/opencv/ray/xformers/llvmlite/cupy，完成安装。
- 版本兼容：vLLM 0.10.2 与 pip 默认安装的 transformers 5.27.1 不兼容（`Qwen2Tokenizer` 缺 `all_special_tokens_extended`）。固定 `transformers==4.57.1`、`tokenizers==0.22.2`，卸载不兼容的 `kernels`；`pip check` 通过。
- **GPU 约束（已更正）**：vLLM 的 compute capability $\ge 8.0$ 检查只针对 bfloat16；V100（7.0）显式用 `--dtype float16` + `VLLM_ATTENTION_BACKEND=XFORMERS` 仍可用。优先 A6000/L20 的 bf16，V100 作为低成本回退。
- 教师 API smoke：计算节点直连可用，短请求 1.56s、35 prompt tokens。
- Warm-start 数据：`scripts/export_sft.py` 从 70 条 train 成功轨迹生成 `data/sft/warmstart_train.jsonl`（2.9M，70 条）。
- G0 smoke：首次 A6000 单卡作业因 transformers 版本失败；修正后重新提交作业 1958758（A6000、1 卡、15 分钟、bf16），当前排队等待 GPU。未跑 AppWorld。

### 2026-12-14（实施计划 + G0 代码骨架）
- 新建 `document/implementation_plan.md`：锁定主 benchmark AppWorld、第二 benchmark 暂缓、baseline 三档、教师 DeepSeek-V4.1-Flash（默认 effort=low）、初始超参（`max_steps=40`、`m=n=4`、`beta=0.5`、`M_fix=3`）、warm-start 用 70 条 train 成功轨迹、G0–G4 验收 Gate。
- G0 代码改造：
  - `msh/config.py` 增加 vLLM 配置（base URL、served model name、模型路径、`max_model_len=40960`、温度）。
  - `msh/students.py` 新增 `VLLMStudent` / `vllm_student` / `student()`；API 学生保留为 fallback。
  - `msh/kappa.py` 新增 `VLLMScorer`：以 token id 发送 prompt，用 `/v1/completions` 的 `prompt_logprobs` 取动作 token 对数概率，完整上下文、不截断。
  - `msh/worker.py`、`scripts/rollout.py`、`scripts/repair_demo.py` 统一通过 `MSH_STUDENT=api|vllm` 选学生；`repair_demo` 增加 `--scorer-backend vllm`、`--iterative`、`--max-fix`。
  - 新增 `scripts/export_sft.py`、`scripts/train_sft.py`（LoRA-SFT + loss mask）、`scripts/evaluate.py`（TGC/SGC + 按场景 bootstrap）、`scripts/smoke_vllm.py`、`scripts/smoke_vllm.slurm`、`scripts/g1_rollout.slurm`。
  - `msh/repair.py` 增加 `repair_iterative`（§4.7）：单步失败时强制修最早候选，沿学生续写到下一个失败；`RepairResult.iterations` 记录每步。
  - `msh/profile.py` 补齐 `rep/cov` 分开、外化收益置信区间、关联组件、行为保留率、历史快照。
- CPU 验证（`normal_test`，8 CPU，未用 GPU）：`pytest` **24 passed, 2 skipped**；SFT 导出 smoke 2 条成功轨迹（49 消息 / 13 assistant 段）；SFT tokenization smoke 7787 tokens / 902 监督 tokens。
- vLLM 环境：`MSH/envs/vllm`（Python 3.11.18、torch 2.8.0+cu128、torchaudio/torchvision）；vLLM 0.10.2 正在安装。GPU smoke 待安装完成后提交（计划：A6000 单卡、15 分钟、只做生成 + `prompt_logprobs`，不跑 AppWorld）。

### 2026-12-14（P0.5 第 1–2 步：路径修正 + 项目内 CPU 环境）
- 第一步（路径修正）：`msh/config.py` 增加 `ENV_ROOT`、`CACHE_ROOT`、`TMP_ROOT`，`APPWORLD_CACHE` 改到 `MSH/envs/cache/appworld`；`msh/counterfactual.py` 的续写临时 JSON 从 `/tmp` 改到 `MSH/tmp`。所有写入仍在项目目录内。
- 第二步（CPU 环境）：创建 `MSH/envs/msh`（Python 3.11.18）。用户级 conda 配置的清华镜像返回 403，改用项目内 `MSH/envs/condarc` 指向官方 `repo.anaconda.com`；`HOME`、`CONDA_PKGS_DIRS`、`PIP_CACHE_DIR`、`TMPDIR`、`HF_HOME`、`TORCH_HOME`、`XDG_CACHE_HOME` 全部指向项目内。
- 依赖安装：appworld 0.1.3.post1、pydantic 1.10.27、torch 2.6.0+cpu、transformers 5.22.1、peft 0.21.2、accelerate 1.15.0、openai 3.46.0、pytest 8.4.2；`pip check` 无冲突。PyPI 直连只有约 5–8 kB/s，改用阿里云镜像；torch CPU 轮子从 `download.pytorch.org` 下载。
- 数据修复：`MSH.zip` 内的 `dataset/appworld/data` 只有 136M，`ground_truth/` 为空（zip 内也只有 153 个空目录）。用 `.tmp/data-0.1.0.bundle`（34,280,074 字节）解包到 `dataset/appworld_rebuild/data`，`data/datasets` 的 sha256 与 manifest 一致；把旧数据保留为 `data.partial`，换入完整数据（164M，5,127 个 ground truth 文件）。
- 验证结果（全部在 `normal_test`/fat01，8 个 CPU，**未申请 GPU**）：
  - 项目 `pytest`：**17 passed**（21.9s）。
  - `appworld verify tests`：**1553 passed**（应用测试）+ **138 passed**（package 测试），43.6s。
  - `appworld verify tasks`：**147/147 完成，exit 0**，2m33s。
- 体积：`envs/msh` 1.5G，`envs/conda_pkgs` 484M，`envs/cache` 282M。
- 下一步：创建 `MSH/envs/vllm`，在**单张 GPU**上做 Qwen3-4B 的最小 smoke（模型加载、短生成、prompt logprobs）；具体资源申请方案先向用户报告，确认后再提交。

### 2026-12-14（大数据中心开发硬约束入档）
- 用户明确四条硬约束，已写入 §0.0，并同步到长期记忆：① 只允许修改 `/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH` 内的文件；② GPU 按量计费，最小申请、先低算力 smoke、结束即释放；③ 一律中文回复，公式与表格按规定的 markdown 写法渲染；④ 每完成重要工作同步本文件。
- 据此修正后续计划：环境、缓存、临时文件都放到 `MSH/envs/`、`MSH/envs/cache/`、`MSH/tmp/`；正式开发前先改 `msh/config.py` 的 `APPWORLD_CACHE` 和 `msh/counterfactual.py` 的 `/tmp` 临时文件路径。

### 2026-12-14（SCU 大数据计算中心：完整还原与环境摸排）
- 项目最终落在 `/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH`。当前机器 `login01`（Rocky Linux 8.5，Slurm），登录节点无 GPU，所有实验必须 `sbatch` / `srun` 提交；§1c 记录队列、GPU、存储与网络。
- 修复 `MSH.zip` 解压中断：`unzip` 报 “overlapped components (possible zip bomb)”，改用 `7z x` 补齐。现在 25,093 个文件 / 14G，`project/msh`、`document`、`paper`、`code`、`dataset`、`model` 均完整。
- 校验：AppWorld `data/datasets` sha256 与 manifest 一致；三个 Qwen 模型分片齐全；90 条 P0 轨迹 70 成功 / 20 失败，与旧记录一致。
- 网络：计算节点可直连外网（火山方舟 401、pypi/github/hf-mirror 200）；百度代理不可用，`MSH_PROXY=""` 必须设置。conda 与 PyTorch 源可达。
- 关键待办：① 建 Python 3.11 环境并安装 appworld + CUDA torch + vLLM；② 在 GPU 节点跑项目测试与冒烟；③ 把 `worker.py` / `rollout.py` / `repair_demo.py` 的学生切到本地 Qwen3-4B（vLLM 服务），把 `kappa.py` 的打分切到 vLLM prompt logprobs；④ 再按 §M.7 做 SFT warm-start 与 T10。本轮只做了还原与摸排，未改代码。

### 2026-11-16（新机器 gajl-hbd-feed001 还原）
- 迁移包解压为 `/home/work/cjy/rsi`。新机器情况和网络结论见 §1b。**本机没有 GPU**，已报告用户。
- 外网：代理固定为 172.31.46.19:8891，CA 改用新证书包；脚本 `~/cjy/envs/proxy_env.sh`、`~/cjy/envs/rsi_env.sh`。
- 环境：venv `/home/work/cjy/envs/msh`（cpython 3.11.14，解释器改用 gcc-12 的 glibc 2.33）；appworld 0.1.3.post1、torch 2.6.0+cpu、transformers 5.22.1、peft 0.21.2、openai 3.46.0。
- 参考仓库：三个仓库按 M.5 的 SHA 下好源码包，放在 `code/`。
- AppWorld 数据：`pdl.sh` 改为 48 路、走 HTTP，拼好 34280074 字节后解包；`data/datasets` 的 sha256 为 `036deb39…024a04`，与 manifest 一致；`version.txt` 为 0.1.0。`appworld verify tests` 报 1553 passed（旧机器记录为 138，口径不同，原因未查），`verify tasks` 147/147 通过。
- 项目测试：15 项通过，2 项跳过（`test_scorer.py` 需要 Qwen3-0.6B）。冒烟 `scripts.rollout --split train --n 1` 成功（82e2fac_1，8 步完成，46 秒），火山方舟 key 与代理可用；输出在 `project/msh/runs/smoke_newhost/`。
- 模型：`model/logs/pdl_models.py` 后台下载中，下完按 HF 登记的 sha256 校验。
- manifest：更新 host、python、platform、数据与模型路径。

### 2026-11-16（整理迁移包）
- 用户决定把项目迁到有 GPU 的服务器。迁移包为 `/home/work/rsi-backup`，结构与 `rsi` 相同；参考代码、AppWorld 数据、模型权重、venv 不打包，来源与还原方法写在 §M.5–§M.6。
- 新增 §M 迁移注意事项：迁移原因、项目背景、核心思想、进度、资源清单、还原步骤、下一步、内网开发注意事项、用户偏好、文件地图。
- 可移植性改动：`msh/counterfactual.py` 续写子进程改用 `sys.executable`（`MSH_PYTHON` 可覆盖）；`msh/config.py` 代理可用 `MSH_PROXY` 覆盖；manifest 补参考仓库 URL/SHA 和模型 HF 仓库名；新增 `manifests/requirements_p0_cpu.txt`；`tests/test_replay.py` 在没有 AppWorld 数据时跳过。原目录 17 项测试通过；迁移包内（无数据、无模型）5 项通过、12 项跳过。
- 迁移包已与原目录逐文件比对（`diff -rq`，排除 `__pycache__`、`.pytest_cache`）：document、paper、project 完全一致，无软链接，共约 93M。

### 2026-11-06（v0.3.1 新增 §12 疑问解释，并入正文）
- 按用户的六个问题新增 §12：画像的对象与字段、失败簇划分、教学 harness 的更新与目标函数、整体流程与 Self-HPO 对比、修复距离详解。
- 新发现：精确意义下 $\kappa_\ell=\log(1/p_\theta)+\mathrm{KL}(\pi^{\rm acc}_\ell\Vert\pi^{\rm acc}_0)\ge\kappa_0$（正文式 (1b)），帮助的作用是让修复在采样预算内找得到。原 §4.4 的 Venmo 示意数字不自洽，已更正。
- 用户决定采用方案 A：参考解对 train 与 dev_val 开放。§12.7 的修改全部并入正文（§2.3、§4.3–4.6、§5.1、§6.2、§6.5、§6.6、§6.8、§7.1–7.3、§10）。代码同步：`msh/infopolicy.py`（`REFERENCE_SPLITS`）、`msh/repair.py`（$L_0$ 修好即停）、`tests/test_infopolicy.py`；17 项测试通过。改动前的方案备份在 `/tmp/proposal_v031_before_merge.md`（临时）。
- 未实现、留到 GPU：`msh/profile.py` 的画像字段（Rep、外化收益、关联组件、保留率、历史）与跨轮簇目录。

### 2026-11-06（P0 收尾，准备迁移 GPU）
- 修复链路调试：续写改为带硬超时的子进程（原进程池中出现挂死两小时的续写）；续写步数预算改为修复步后再给 15 步；$\kappa$ 打分只计算动作位置的 logits。单条轨迹在定位、反事实验证、$L_0$ 修复上成功，在长上下文打分处 OOM。
- 用户决定 P0 剩余部分（端到端演练、$\kappa$ 实测）放到 GPU 机器上做；本机停止实验。状态与迁移清单见 §2。

### 2026-11-06（P0 环境与采样）
- 环境：venv `/home/work/cloud/envs/msh`（Python 3.11）；appworld 0.1.3.post1（PyPI 最新），数据 0.1.0 放 `rsi/dataset/appworld`。`appworld verify tests` 138 项通过，`verify tasks` 147/147 通过。torch 2.6.0+cpu、transformers 5.22.1、peft 0.21.2。
  - 坑：glibc 2.17 + gcc 4.8 无法编译新版 libcst / greenlet，安装时加 `--only-binary=libcst,greenlet`；AppWorld 数据从 S3 单连接很慢（约 4KB/s），改为 24 路分段并行下载（`dataset/appworld/.tmp/pdl.sh`），约 7 分钟完成。
  - 坑：本 shell 中 `VAR=... && $VAR` 不展开，命令里一律写全路径；`pkill -f` 会匹配到自己的命令行，杀进程用 PID。
  - 坑：AppWorld 用 freezegun 冻结 `time.time()`，计时用模块加载时保存的真实时钟。
  - 坑：父进程加载 torch 模型后再 fork 子进程会 OOM；续写最终改为带硬超时的独立子进程（`msh/worker.py`）。
- 数据口径（T1）：0.1.3.post1 的 train 90 题 / 30 场景、dev 57 / 19、test_normal 168 / 56、test_challenge 417 / 139，与 PSP、Harness-Zero（147）一致；AppWorld 论文 v1 的 105/60 是旧口径。dev 按场景拆为 dev_val（9 场景，教学 harness 用）和 dev_sel（10 场景，接受检验与选 checkpoint）。见 `project/msh/manifests/`。
- 模型：Qwen3-0.6B、Qwen3-1.7B、Qwen3-4B-Instruct-2507 下载到 `rsi/model/`（外部存储）。参考代码：AppWorld（42b5bcf）、Harness-Zero（8697d54）、AppWorld leaderboard（e903f4a）在 `rsi/code/`。
- H_0：按官方 simplified ReAct code agent 与官方 prompt 重新实现（上游 agent 包依赖 appworld 0.2.0.dev0）。前缀重放测试通过。
- P0 学生：API 模型 deepseek-v4-flash（thinking 关闭）。train 90 题：TGC 77.8%（70/90），SGC 60%，中位 16 步、50 秒/题，共用 11.9M 输入 token。得到 20 条失败轨迹供修复。
- 教师观察：deepseek-v4.1-flash 在 reasoning effort = low 时，定位任务仍用约 1.2 万推理 token、约 150 秒；设成 minimal 也差不多，说明该参数对推理长度影响很小。教师 max_tokens 已调到 24000。

### 2026-11-06（方案 v0.3.1）
- 精读 v0.3 新增 6 篇 + 补充检索新发现 5 篇（CausalFlow、AHEAD、Before They Can Solve、HAD、Scaffold Separations），笔记 `reading_notes/g8`、`g9`。结论：三个贡献都无实质冲突，CausalFlow（反事实定位）、COVE / HAD（内化与外化）、COVE 记忆释放与 Self-HPO 难题集（剪枝、预算转移）是相关思想来源。
- 新建 `document/MSH_CoEvolution_Research_Proposal.md`（v0.3 保留）。按用户要求，定位为"把已有好思想融入协同进化回路并加入新理解"，不做过度防御；新增思想来源表（§3.1），更正三张对比表，补强组件感知数据生成、外化防护、结构性组件来源、迭代修复、$\beta$ 敏感性。
- 教师 API 配置：DeepSeek-V4.1-Flash（火山方舟接入点 `ep-20261029211152-2mbnj`），thinking 开启，reasoning effort = low，凭据在 `project/msh/.env`（600，gitignore）。实测可用。
- 规则：用户要求写方案时不必过度防御，重点是把好思想串成逻辑清晰的整体。

### 2026-11-05（科研方案 v0.3）
- 新建 `document/MSH_CoEvolution_Research_Proposal_v0.3.md`，作为项目初版方案；v0.1、v0.2 保留。
  - 主问题：一个能力缺口该由模型学会，还是由 harness 补上。
  - 三个贡献：MSH（最小充分帮助）；按可学性（修复距离 $\kappa$）与可部署性做内化/外化分流；模型、部署 harness、教学 harness 共享帮助画像的三方共同促进系统。
  - 主指标：联合性能 $J(\theta,H)$，强制附带 $J(\theta,H_0)$ 与 2×2 交互项。
  - 可部署性判定保留 D1–D4 四个候选，实验中比较。
- 方法总图：`document/figures/msh_coevolution.svg`。
- 新增竞争文献 6 篇（COVE、Model or Harness?、Ecdysis、Self-HPO、CoHARL、CoEvo-RSI），已加入 `paper/` 和索引。COVE 与贡献 2 最接近，已写入 v0.3 §3.4 的边界说明，并作为基线。
- 下一步：按 v0.3 §7.6 制定 P0（本机 CPU 链路）的实施计划。

### 2026-11-05（研究文档 v0.2）
- 用户说明：算力和 token 由公司提供。先在本机把链路搭通，再迁移到 GPU 开发机。
- 新建 `document/Minimal_Sufficient_Help_Research_Spec_v0.2.md`（MSH：最小充分帮助），v0.1 保留不动。核心改动：
  - 主信号由梯度对齐 VALU 改为修复距离 $\kappa$，即修复后目标动作分布到学生策略的 KL，分解为依赖度与稀有度两项；
  - 帮助只作用于经反事实验证的决定性步，用拼接构造数据，取代 F2S 事后转换；
  - 教学 harness 以"覆盖率不降、修复距离更低"为目标进化。
- 规则：markdown 中的公式按 v0.1 的写法：行内用 `$...$`，独立公式用单行 `$$...$$` 且前后空行，表格里的竖线用 `\mid`、`\lVert`、`\lvert`，不用 Unicode 上下标代替公式。

### 2026-11-05（LAHE 文献调研与评估）
- 输入：用户提供的 idea 文档 `document/Learning_Aligned_Harness_Evolution_Research_Spec_v0.1.md`（LAHE：VALU + LOHI + F2S）。
- 文献：检索并下载 35 篇强相关论文到 `paper/`，分 7 类（A 协同进化 / B 训练期脚手架 / C 提示与特权信息 / D 学生状态纠错 / E 学习效用 / F 教学理论 / G 环境与搜索器）。索引在 `paper/README.md`，全文文本在 `paper/_txt/`。核心 arXiv ID 都已通过 arXiv API 核实。
- 精读：7 组并行精读，加上补读 LEAP，逐篇笔记在 `document/reading_notes/g1–g7*.md`。
- 产出：
  - `document/reference_paper.md`：组件覆盖表、分主题证据、公式与诊断速查、新增必做对照 N1–N15、统计协议、spec 勘误、逐篇速查卡。
  - `document/idea_assessment.md`：多维度评估、逐条创新性核对、缺陷 T1–T6 / M1–M10 / R1–R3，以及可选方向 A–D。
- 主要结论：
  - idea 部分成立，但各组件都有先例。最近的竞争工作是 PSP（AppWorld + Qwen3-4B）、Harness-Zero（AppWorld）、SkillScaffold、HiLL、HarnessAdapt-RL、NICE。
  - 仍然空白的是两块：同一失败状态、同预算下的"可教性"受控对照；学习效用代理在 agent 场景的验证。
  - F2S 有三处反证（PSP D.4、Scaf-GRPO F.5、SAGE）。
  - 本机没有 GPU，是首要阻塞。

### 2026-11-05（环境）
- 用户以 root 执行 `chown work:work /home/work/cloud`，work 获得外部存储写权限。此后只用 work 用户。
- `~/research`（13G，265340 个文件，含 129 个软链接）迁入 `/home/work/cloud/research`，原位置改为软链接。迁移方式是 `cp -a`，然后用 `diff -rq` 逐文件比对，确认无误后才删除原目录。比对中只有 `.git/index`（213 个）和 `.git/config`（34 个）不同，原因是 VSCode 的 git 插件扫描了副本，刷新了 index 缓存，并写入了 `vscode-merge-base`。工作区文件全部一致，抽查的仓库 `git status` 是干净的。
- `rsi/dataset`、`rsi/model` 改为指向 `/home/work/cloud/rsi/` 下对应目录的软链接。
- 系统盘可用空间由 448M 增加到 13G。
- 建立工作目录 `/home/work/rsi`（code/dataset/document/paper/model/project），确定目录存放规则。
- 摸排开发机存储、GPU、网络情况（见 §1），建立本文件。

### 2027-01-19（排雷完成：仿真两个 bug；base 口径按预注册裁决；"退化"断言撤回）

- **仿真审计（A）抓到两个 bug**：`stratified_adv` 用 `np.empty_like` 后 `+=`（未初始化累加，优势翻倍）；EB 的 `v̂` 用掩码数组求方差（低估 1.5–4×）。修复后 **`w=0` 时 EB 与 vanilla 逐位一致**，相图与大方向一致：模块 1 全程略差于 vanilla（−0.4~−1.3pp）、**EB 始终优于 fixed**、模块 2 在 ΔR≥12pp 翻正。
- **B/C**：`0.3740` 是数字巧合（biTraj 三 seed 均值 vs 今天 vanilla seed-0）；题内采样方差在五个 checkpoint 上相同 ⇒ 排除"base 方差大"。
- **D 独占 base avg@4 = 0.3695** ⇒ 按预注册边界（≤0.375）采用 avg@4；四个 checkpoint 相对 base 全在 **±1.6pp** 内 ⇒ **撤回"相对基座退化"与"复现 TACA −5.27pp"的断言**。
- **C-1**：五环境统一口径表只覆盖 BFCL（部分）与 Math-Scaffold（完整）。
- 全部作业结束，队列清空；本轮 GPU ≈ 1.7 h。

### 2027-01-03 凌晨（Track B 完成：EB 把干预量压到 1/5.8，avg@4 差 +0.45pp）

- **训练期**：`TIM` 26.2% → **4.5%**、`MGM_sign` 9.9% → 1.8%、`dA_clean_assist` −0.121 → −0.025；`eb_weight` 均值 0.107、**30%（18/60）步数模块 1 完全关闭**、中位 τ̂² 0.0082 ⇒ **与 E125 仿真预测一致**。
- **Bare MATH-500**：500×1 曲线三点全胜（+2.0 / +3.0 / +2.6pp），但**判定口径 avg@4 只有 +0.45pp（SE 1.37，t=0.33）** ⇒ 曲线差异主要是单样本噪声。
- 相对基座 0.410：固定 η −6.2pp、EB −5.8pp；两臂都退化，EB 略轻但不显著。
- **方法学教训**：500×1 曲线会系统性夸大 2–3pp 臂间差，历史曲线结论应按噪声量级对待。
- 支出约 19.6 GPU·h；所有作业已结束。

### 2027-01-02 深夜（S-2 两个可计算 hint 均未过门；Track B 已提交）

- **S-2（job 2145184，各 512 eps）**：`milestone` ΔR **+0.4pp**（z=0.09）、`code` ΔR **−7.0pp**（z=−1.72）⇒ 两个候选都没过 ΔR≥+15pp、z≥4 的门控，`code` 方向为负。
- **8 个 prompt 型脚手架并排看：无一达到 ΔR≥+10pp 且 z≥3** ⇒ 稳定的零结果，可写成边界条件："prompt 型提示改变 token 分布（TIM 26–33%），但不改变组内奖励结构"。
- **Track B 已提交**（job 2145190 `biStrat` vs `biStratEB`，60 步 prompt 50%；评测 2145193 链式：曲线 500×1 + 终态 avg@4），预算约 18 GPU·h。
- `math_eval` 新增 `--samples`（avg@N），并继续落盘逐题分数。

### 2027-01-02 晚（工作单 01-12 / 01-13：E120 收尾 + EB 仿真与实现 + 可计算 hint 探针）

- **E120 收尾**：seed-1 续训跑完（61–200）。两 seed × 200 步终态配对差 −1.20pp / +3.40pp，**合并 +1.10pp（SE 1.84，t=0.60）⇒ 无分叉**；四格全部低于基座 0.410。
  **教训**：seed-1 续训没开 `--snapshot-every`，Bare 曲线无法重建。
- **EB 仿真（P0-2）**：插件式方差低估 25% ⇒ ΔR=0 时 EB 仍保留 21% 权重（拟合噪声）；无偏修正后 ΔR=0 正确关闭，但 **ΔR=10pp 时 45.9% 误关、权重仅 0.049**。⇒ 16×G8 的信息量无法区分 0 与 10pp。
- **EB 实现（P0-1）**：`biStratEB`/`biFullEB`，权重性质锁定 + 滑动窗口 + 每步落盘 τ̂²/权重/η_EB；单测 6 条。
- **可计算 hint（P0-3）**：`milestone` / `code` 两候选，覆盖率 33.1% / 23.4%，**零泄露**；探针 job 2145184（2 卡 × 512 eps）门控 ΔR ≥ +15pp 且 z ≥ 4。

### 2027-01-02（Step 2 冒烟：TIM 27.2% 过门；**`dA_clean_assist` 五步全负，50% 蓝图在训练器里增益归零**）

- `biFull` × prompt 50% × 5 步：TIM 中位 26.4%、`MGM_sign` 14.3%、`γ_ref = 0.736` 已预注册；`grad_norm` 0.037 稳定。
- **`R_hint` 0.228 vs `R_no_hint` 0.231（ΔR −0.3pp，SE 3.3pp）**；与 probe 的 +10.9pp 合并后 **+1.2pp（z=0.38）** ⇒ **R-2 的"50% 有效"被证伪**。
- 实测 308 s/步 ⇒ 60 步 5.1 GPU·h/臂，6 臂 ≈ 31 GPU·h。
- **Step 3 暂缓提交**，等外部模型在"照跑 6 臂 / 缩成 4 臂 / 换 E1 scaffold"之间裁决。
