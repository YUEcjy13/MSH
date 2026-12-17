# 下一阶段执行计划：P0 链路搭建 + 前置准备（待审查）

> 2026-11-05。对应 v0.3 方案 §7.6 的 P0。
> **执行状态（2026-11-06）**：T0–T6、T9、T11 完成；T7、T8 代码与测试完成，T10 端到端演练未完成。剩余部分迁移到 GPU 机器上做，详见 `progress.md` §2。
> 目标：在本机（无 GPU）上把 MSH 的完整数据链路跑通，并测出每个失败状态的真实成本，为迁移到 GPU 开发机做好准备。这一阶段不训练模型，不出论文结论。

## 1. 这一阶段要回答的问题

1. AppWorld 能否在本机稳定运行？前缀重放是否 100% 确定？
2. "重放前缀 → 替换一步 → 无帮助续写 → verifier 判定"这条反事实链能否跑通？
3. 帮助阶梯 $L_0$–$L_4$、泄漏过滤、拼接构造能否产出合法轨迹，并通过 verifier 复验？
4. 修复距离 $\hat\kappa$ 的计算是否正确（单元测试）？
5. 每个失败状态的成本是多少：环境步数、生成 token、教师 token、耗时？由此估算 GPU 阶段的预算。
6. 数据口径：AppWorld train/dev 实际有多少任务、多少场景（论文 105/60，Harness-Zero 说 147，PSP 用 90/57）。

## 2. 需要联网获取的资源

### 2.1 代码（放 `rsi/code/`，只读参考，记录 commit SHA 与许可证）

| 资源 | 用途 | 许可 | 优先级 |
|---|---|---|---|
| `StonyBrookNLP/appworld`（含 `experiments/` 中的 simplified agents） | 主环境与部署 harness 起点 $H_0$ | Apache-2.0；`.bundle` 内容不得公开传播 | P0 必需 |
| `metaevo-ai/harness-zero` | AppWorld 上的审查 / 替换 / SFT 数据构造，作为 F2S 类强基线和 warm-start 数据来源参考 | Apache-2.0 | P0 必需 |
| `StonyBrookNLP/appworld-leaderboard` | 官方 GPT-4o 等 agent 在 train/dev 上的轨迹输出，可用来调试重放与定位，不必先花 API 钱 | 未声明许可，只做本地分析 | P0 建议 |
| `gepa-ai/gepa` | 部署 harness 搜索基线与反思格式 | MIT | P1 |
| `Vaidurya00/SkillScaffold` | $U_{\rm grp}$ 代理基线 | Apache-2.0 | P1 |
| `Andree-9/HiLL` | hint reliance $\rho$ 代理基线 | 未声明许可，只参考不复制 | P1 |
| `krafton-ai/WHALE` | 交替协同进化基线 | Apache-2.0 | P1 |
| COVE 官方代码（论文称已开源，地址待查） | 分流基线 | 待查 | P1 |

说明：本机 git 是 1.8.3，没有 git-lfs，AppWorld 仓库里 LFS 跟踪的 `.bundle` 文件 clone 不下来。所以环境本身用 `pip install appworld` 加 `appworld install` 安装（解包到 site-packages），仓库 clone 只用于阅读 experiments 代码。必要时用 pip 安装新版 git 或 git-lfs。

### 2.2 数据（放 `rsi/dataset/`，即外部存储）

| 资源 | 获取方式 | 说明 |
|---|---|---|
| AppWorld 任务与数据 | `appworld download data`，用 `APPWORLD_ROOT` 指到外部存储 | 测试集答案不在包内，不读取 |

### 2.3 模型权重（放 `rsi/model/`，即外部存储）

| 模型 | 大小（约） | 用途 |
|---|---|---|
| Qwen3-0.6B | 1.5 GB | CPU 上调试 $\hat\kappa$ 计算与本地学生链路 |
| Qwen3-1.7B | 4 GB | 同上，作为稍强的本地学生 |
| Qwen3-4B-Instruct-2507 | 8 GB | 正式学生；本阶段只下载、做少量 CPU 前向校验，供迁移 GPU 后直接使用 |

来源：HuggingFace（走代理）或 ModelScope，下载后记录 revision。

### 2.4 Python 环境

- 新建独立环境 `msh`（Python 3.11，AppWorld 要求 3.11+），放在外部存储 `/home/work/cloud/envs/msh`，不占系统盘。conda 源被代理拦截，所以用现有 3.11 解释器创建 venv，pip 走内网镜像。
- 主要依赖：`appworld`、`appworld-agents[simplified]`、`torch`（CPU 版）、`transformers`、`peft`、`openai` / `litellm`（调用 API 模型）、`pandas`、`pytest`。
- 不改动现有 `research` 环境。

### 2.5 文献

- 精读 v0.3 新增的 6 篇（COVE、Model or Harness?、Ecdysis、Self-HPO、CoHARL、CoEvo-RSI），笔记写入 `document/reading_notes/g8_internalize_coevolution.md`。重点核实 COVE 的路由与内化细节，以及 Self-HPO 是否已经做过"模型学会后精简 harness"。
- 做一次补充检索，范围限定为"模型–harness 分工 / 能力内化与外化 / 最小帮助"，确认 v0.3 的三个贡献没有新出现的冲突。

## 3. 本机要做的事（代码放 `rsi/project/msh/`）

| 编号 | 任务 | 产出 | 验收标准 |
|---|---|---|---|
| T0 | 建 `msh` 环境，安装 AppWorld，下载数据，跑 `appworld verify tests` / `verify tasks` | `environment_manifest.json`（版本、SHA、数据 hash） | 官方校验通过 |
| T1 | 数据口径核对：统计 train/dev/test 的任务数与场景数，生成按场景切分的划分文件 | `splits_manifest.json`、口径说明 | 无跨集合的场景；与三种口径的差异有解释 |
| T2 | 跑通 $H_0$（simplified ReAct code agent）+ API 模型，在约 10 个 train 任务上采样；轨迹记录器保存每步消息、代码、执行输出、token、verifier 结果 | `trajectory_schema.json`、样例轨迹 | 每条轨迹可完整回放查看 |
| T3 | 前缀重放：重置环境、按序执行已记录代码，比较每步输出与数据库状态；顺带测清 `save_state/load_state` 的覆盖范围（README 写明它只回滚数据库，不含解释器变量） | `tests/test_replay.py` | 重放 100% 一致 |
| T4 | 反事实续写器：从第 $k$ 步替换动作后，让学生无帮助续写 $n$ 次，估计 $\hat Q$；4 核 CPU 上做进程级并行 | `counterfactual.py` + 测试 | 同一输入重复运行结果可复现（固定种子） |
| T5 | 决定性步定位器（教师 LLM 给候选步 → 反事实验证） | `locator.py` | 在 leaderboard 轨迹或自采轨迹上能输出 $k^\star$ 或"多步失败" |
| T6 | 帮助阶梯 $L_1$–$L_4$ 生成器 + 信息白名单 + 泄漏过滤（禁读测试断言、评测脚本、非 API 数据） | `ladder.py`、`leak_policy.md` | 泄漏测试用例全部拦截 |
| T7 | $\hat\kappa$ 计算：transformers 前向计算动作的对数概率（带帮助 / 不带帮助） | `kappa.py` + `tests/test_kappa.py` | 玩具离散分布上 $\hat\kappa$ 与精确 KL 一致；式 (1) 的分解等式成立 |
| T8 | 拼接构造与导出：生成 $\tilde\tau$，删除帮助消息，导出 SFT 格式（含 loss mask），再用 verifier 复验 | `splice.py` + 测试 | 拼接轨迹 100% 通过 verifier 复验；输出中无帮助残留 |
| T9 | 帮助画像 $\Phi$、分流规则、组件档案的数据结构（先做骨架，不调参） | `profile.py`、`routing.py` | 能从 T10 的结果生成画像表 |
| T10 | 端到端小规模演练：对 10–20 个失败状态跑完整链路 | 演练报告：单步可修复率、档位分布、每状态成本 | 链路无人工干预跑完；成本数字可用于 GPU 预算估算 |
| T11 | 文档：`APPWORLD_API_MAP.md`、泄漏政策、实验 manifest 模板；更新 progress.md | 文档 | — |

**本阶段的学生模型**：P0 只验证链路，不验证结论。多轮续写用 API 模型扮演学生（快）；$\hat\kappa$ 需要对任意动作算对数概率，API 一般给不了，所以用本地 Qwen3-0.6B/1.7B 在 CPU 上算，只用来测试代码正确性。迁移到 GPU 后，学生、续写、$\hat\kappa$ 统一换成 Qwen3-4B。

## 4. 需要你确认或提供的

1. **API 资源**：教师用哪个模型？P0 期间扮演学生的模型用哪个？接口地址与 key 怎么给（我会放在项目 `.env`，权限 600，不进代码和日志）？有没有调用预算上限？
2. **下载许可**：同意按 §2 下载代码、AppWorld 数据和三个 Qwen 模型（共约 14 GB，全部放外部存储）吗？
3. **环境位置**：`msh` 环境放外部存储 `/home/work/cloud/envs/msh`，可以吗？
4. **GPU 开发机**：大致配置（卡型、数量）知道的话告诉我，T10 会按它估算后续阶段的预算。
5. **文献补读**：§2.5 的精读与补充检索，是和 P0 并行做，还是先做完再开始 P0？

## 5. 执行顺序

1. 环境与资源：T0 → T1，同时下载模型、clone 参考代码。
2. 基础链路：T2 → T3 → T4。
3. MSH 组件：T5、T6、T7 可以并行，然后 T8。
4. 汇总：T9 → T10 → T11。
5. 文献补读（§2.5）按你的选择并行或前置。

## 6. 风险

| 风险 | 应对 |
|---|---|
| AppWorld 依赖或 `appworld install` 在 CentOS 7（glibc 2.17）上出问题 | 先在 venv 中试装；不行就换 manylinux 兼容版本，或请求在 GPU 开发机上直接装 |
| 代理不稳，模型下载中断 | 支持断点续传（huggingface-cli）；备选 ModelScope |
| CPU 上 AppWorld 续写慢 | P0 只跑 10–20 个状态；记录耗时，用于估算 |
| API 学生和最终的本地学生行为不同 | P0 只验证链路；所有结论性统计留到 GPU 阶段 |
| `.bundle` 内容外泄 | 解包内容只留本机，不进任何仓库或文档 |
