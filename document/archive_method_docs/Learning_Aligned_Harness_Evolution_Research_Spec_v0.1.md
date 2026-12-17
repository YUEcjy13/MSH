# Learning-Aligned Harness Evolution（LAHE）研究项目文档

> **中文暂定名**：面向模型学习的 Agent Harness 主动干预与协同进化  
> **英文暂定名**：*From Execution Scaffolds to Learning Scaffolds: Learning-Aligned Harness Evolution for LLM Agents*  
> **版本**：v0.1（研究假设与可执行验证方案；**不是**已经完成的研究结论）  
> **截至日期**：2026-11-05  
> **主要读者**：接手项目的科研 Agent、实验 Agent、研究工程师与论文写作 Agent  
> **核心参考论文**：Yu et al., *Co-Evolving Harnesses and Models: On-Policy Correction Helps Weaker Models Catch Up Where Imitation Fails*, arXiv:2609.09134v1（已由研究发起者提供 PDF）  
> **最高优先级要求**：先完成可证伪的机制验证，再决定是否扩展到大型自动进化框架；严禁把假设写成已验证结论。

---

## 0. 给接手 Agent 的执行摘要（必须先读）

### 0.1 项目一句话

传统 Harness 自进化围绕**当前 Agent 执行成功率**修改提示词、工具和执行钩子。本项目探索是否能够围绕**当前策略模型的学习需求**修改 Harness，使其主动产生更有利于后续模型参数训练的可验证交互经验，并用局部训练效用信号指导下一轮 Harness 演化。

### 0.2 两项相互依赖的拟议创新

1. **Verifier-Aligned Learning Utility（VALU，验证奖励对齐的学习效用评估）**：使用真实任务验证奖励产生的目标策略梯度，与候选 Harness 数据的 SFT 更新方向比较，估计**当前模型参数附近、一个小更新步的局部收益方向**。初始标量代理为 $U(H)=-g_R^\top g_H$。不声称它能直接预测上百步训练后的最终成功率。
2. **Learning-Oriented Harness Intervention（LOHI，学习导向的 Harness 主动干预）**：在真实失败状态上，受控地调整反馈粒度、观察呈现和错误恢复的决策委托方式，使学生能从原本的错误中产生经过环境验证、可映射到目标部署状态的正确动作，再由 VALU 给 Harness 修改提供反馈。

**联动机制**：当前模型失误 → Harness Optimizer 提出原子化教学干预 → 配对重放并验证 → 将纠错过程转换为部署状态下合法的监督 → VALU 估计局部学习价值 → 选择干预 → 进行正常的一次模型训练 → 使用新模型更新诊断和干预。

### 0.3 必须优先回答的科学问题

- **RQ1 / 现象**：在相同错误状态、相近 Rollout/教师/训练 Token 预算下，自动代办、错误提示、自主纠错、直接给答案这几类 Harness 是否产生实质不同的**可迁移后训练收益**？
- **RQ2 / 代理**：$-g_R^\top g_H$ 的排序/符号，在 AppWorld 这种稀疏奖励、多步骤场景下是否稳定且与**真实的一步/少步更新收益**有关？与完整 SFT 收益的关系可以有多弱？
- **RQ3 / 搜索**：在相同**总计算预算**下，使用 VALU 指导 LOHI 是否优于任务通过率、可训练轨迹比例、难度或随机搜索？
- **RQ4 / 动态性**：模型训练后，最有学习价值的干预是否发生变化；更新评估信号是否优于一直使用旧信号？
- **RQ5 / 归因**：观察到的增益究竟来自更多数据、教师提示、Harness 运行期补偿、部署环境匹配，还是模型本身学到可迁移能力？

### 0.4 明确不做什么

- **不**把“交替优化模型和 Harness”当作独立创新：Co-Harness、WHALE、HarnessAdapt-RL 等已经研究。
- **不**把“训练期 Harness 随模型能力变化”当作新概念：HarnessRL 和 HarnessAdapt-RL 已研究。
- **不**把“用奖励梯度挑训练数据”当作新算法：NICE 已提供直接先例；LESS/LoGra 等已有大量数据影响研究。
- **不**在每个 Harness 候选上额外进行完整 LoRA/GRPO 试训练作为最终算法。少量对照训练仅用于科研验证。
- **不**允许训练期 Harness 在学生实际执行时读取隐藏 ground truth、评分断言或作弊性答案。
- **不**声称一阶梯度对齐能保证多步非凸优化、跨 Harness 迁移或长期 RSI 单调改进。

### 0.5 暂定首选技术栈

| 层 | 首选 | 原因 | 备注 |
|---|---|---|---|
| 主环境 | AppWorld 官方环境与 Simplified ReAct Code Agent | 多应用、多步骤、数据库状态验证；支持状态保存恢复 | 官方仓库 `https://github.com/StonyBrookNLP/appworld` |
| 学生模型 | `Qwen/Qwen3-4B-Instruct-2507` | 4B、开源权重、非思考模式、可 LoRA/梯度计算 | 需基线预实验保证奖励既不全零也不饱和 |
| 执行服务 | vLLM（初始推理），HF Transformers + PEFT（梯度） | 服务和反向计算分离 | 精确固定 tokenizer、消息模板和版本 |
| Harness 搜索 | GEPA + 自定义 Adapter | 轨迹反思、候选生成、Pareto 保留 | `https://github.com/gepa-ai/gepa` |
| 理论/代码参考 | NICE、LESS | 奖励对齐的数据影响和低维梯度表示 | 不可原样照搬为创新 |
| 初期微调 | TRL + PEFT | 比大型 RL 训练基础设施更快落地 | 先 SFT 后 RL |
| 后期 RL | veRL 或 Agent Lightning v1（二选一） | 多轮工具交互、真实 Harness 训练 | **不要**第一阶段同时接入二者 |
| 次级环境 | τ-bench 系列（固定版本） | 跨任务形态泛化 | 上游仓库 2026 年已有 τ³ 变化，必须 pin 版本 |

### 0.6 文档证据标签

- **[论文结果]**：有源论文实验支持，带出处。
- **[理论结论（有限条件）]**：由清楚列出的数学假设推得，不等于完整实证。
- **[研究假设]**：尚未验证。
- **[工程建议]**：优先级、参数和预算是规划起点，需要 Pilot 校正。
- **[示意]**：数字、任务中的伪 API 或图例为解释性构造，不能当成实验结果。

---

## 1. 研究背景与问题定义

### 1.1 什么是 Agent Harness

对于同一个底座大模型 $M_\theta$，Agent 的可观测行为不仅取决于参数 $\theta$，还取决于外围执行系统 $H$。本项目将 Harness 定义为：

$$H=(P,\mathcal T,K,C,E),$$

其中：

- $P$：System Prompt、任务指导、技能与行为协议；
- $\mathcal T$：模型可调用的工具集合及工具适配器；
- $K$：执行 Hook、参数检查、错误反馈、恢复控制等中间件；
- $C$：历史消息/工具输出裁剪、摘要、记忆和上下文编排；
- $E$：任务执行控制、终止条件、环境与工具交互方式。

**同一 $\theta$ 搭配不同 $H$，任务成功率和轨迹分布都可能变化。** Harness 自进化通常固定 $\theta$，根据成功率、错误轨迹和反思，对 $H$ 进行候选式搜索。

### 1.2 从执行优化到学习机制优化

传统候选选择：

$$H^*_{\rm exec}=\arg\max_{H\in\mathcal H}J(\theta,H),$$

$$J(\theta,H)=\mathbb E_{x\sim\mathcal D_{\rm task},\,\tau\sim p_{\theta,H}(\tau\mid x)}[R_x(\tau)].$$

- $x$：具体任务；$\mathcal D_{\rm task}$：目标任务分布；
- $\tau$：从任务开始到结束的执行轨迹，包括模型动作、工具调用和环境观测；
- $p_{\theta,H}$：当前模型与 Harness 共同诱导的轨迹分布；
- $R_x(\tau)$：由环境 Verifier 判定的奖励（例如全任务完成为 1，否则 0）。

这种目标**只看当前执行效果**。当模型训练也进入闭环时，Harness 还决定训练时能看到哪些状态、是否得到纠错反馈、哪些动作是学生自己作出的、哪些被外部代码代劳。因此可能出现：[研究假设] $J(\theta,H_A)>J(\theta,H_B)$，但用 $H_B$ 生成的经验训练模型后，$\theta'_B$ 的可迁移能力反而强于 $\theta'_A$。**这不是已知普遍规律，必须通过控制实验验证。**

### 1.3 为什么不能只最大化“可训练轨迹比例”

HarnessAdapt-RL 已经研究了“任务通过率或可训练轨迹比例提高，且另一指标不下降”作为候选接受规则。这是强基线，但“可以拿来训练”与“能使当前模型在目标任务上学到新能力”并非定义上的同一件事。例如：

- 代码 Hook 自动完成修复：任务可能通过，却不给学生提供可执行的正确恢复动作；
- 全答案提示：学生会复制，轨迹有效，但可能无法在部署时去掉提示；
- 细粒度约束反馈：任务不一定最高分，却可能促使学生主动形成正确检查和恢复动作；
- 过难或不充分反馈：失败很多，但未必是可学习经验。

所以“执行成功率”“可训练样本占比”“真正的后训练收益”应当**分别定义和测量**。

### 1.4 附件论文的直接启发（不可误述）

Yu et al. (2026, arXiv:2609.09134v1) 在七类企业 Agent 任务上报告：主要学生模型在基础 Harness 下平均成功率 29.2%，进化 Harness 后 78.0%；在进化 Harness 下直接模仿强教师完整轨迹，下降至 63.1%；改为基于学生自己轨迹的局部专家纠错，达到 79.7%。论文进一步分析了完整模仿带来的规划策略漂移和 Harness 适配损害。[论文结果，见附件 PDF pp.4–7, Table 1/3, Appendix B]

**严禁从此直接推出**“弱 Harness 生成的数据一定更好”或“我们的梯度评分能准确预测完整 SFT”。附件论文证明的是模型更新与 Harness 适配之间的冲突，以及学生状态上的局部纠错可缓解该冲突。作者在结论中提出将 Harness 搜索变为感知后续模型微调的优化问题，尚未充分验证我们拟议的目标。

### 1.5 两个易混的系统目标

**目标 A：更好的模型–Harness 联合系统**

$$J_{\rm pair}(H)=J(\theta'_H,H),\quad \theta'_H=\mathrm{Train}(\theta,D_H).$$

**目标 B：模型自身在统一部署环境中的可迁移能力（本项目主目标）**

$$J_{\rm transfer}(H)=J(\theta'_H,H_{\rm serve}),$$

$$\Delta_{\rm transfer}(H)=J(\theta'_H,H_{\rm serve})-J(\theta,H_{\rm serve}).$$

- $H_{\rm learn}$：训练期可增加受控反馈、纠错与教学支持的 Harness；
- $H_{\rm serve}$：固定的、运行时合法的部署 Harness，不得获得训练期隐藏反馈；
- $\theta'_H$：使用由 $H$ 产生的数据更新得到的模型。

主研究聚焦目标 B，目标 A 作为共同报告的次级目标。只有证明固定部署 Harness 下的性能提高，才能更有力声称能力进入了模型参数。

---

## 2. 研究目标、假设与可证伪标准

| ID | 假设 | 必须做的验证 | 直接反证/终止信号 |
|---|---|---|---|
| H1 | 同一失败状态上的不同 Harness 教学机制能产生差异化的可验证动作监督 | 配对重放、动作与反馈归因 | 有效监督完全由统一教师生成，Harness 机制差异消失 |
| H2 | 不同干预数据在**相同训练预算**下造成不同固定部署 Harness 的模型提升 | 从同检查点训练，任务分组隔离 | 改进仅在带教学提示的训练 Harness 下存在 |
| H3 | 局部奖励对齐评分比可训练率、Loss、随机选择更能识别有益修改 | 真实一/少步更新验证、相关性和排序 regret | 分数对随机种子高度敏感，且等预算不优于简单指标 |
| H4 | LOHI+VALU 在相同总预算下优于执行优先搜索 | GEPA 同预算对照 | 额外打分耗时超过节省/最终收益 |
| H5 | 模型更新后最优教学干预会发生变化 | 冻结旧信号 vs 每轮重算 | 旧信号同样有效，动态更新必要性不足 |

**推荐先验证顺序：H1→H2→H3→H4→H5。** 若 H1/H2 未成立，不开发完整自动框架；若 H3 未成立，保留干预研究，替换评分器。

---

## 3. 核心公式、符号与理论含义

### 3.1 符号表

| 符号 | 类型 | 解释 |
|---|---|---|
| $t$ | 整数 | 第 $t$ 个 RSI 迭代轮次 |
| $\theta_t$ | 模型参数 | 当前策略模型权重；第一阶段仅对统一的 LoRA 参数子空间评估梯度 |
| $H_t$ | 执行配置 | 当前 Harness；允许按受限算子修改 |
| $\delta H$ | 离散编辑 | 一个原子化的 Prompt/Feedback/Recovery/Observation 改动 |
| $H\oplus\delta H$ | 执行配置 | 应用该改动后的 Harness |
| $H_{\rm serve}$ | 执行配置 | 固定部署参考 Harness（主实验冻结） |
| $x$ | 任务 | 包含用户要求与初始环境状态 |
| $s_k$ | 决策状态 | 第 $k$ 步模型可见的消息历史、工具结果和 Harness 信息 |
| $a_k$ | 模型动作 | 第 $k$ 步模型生成的工具调用/代码/回复（Token 序列） |
| $\tau$ | 轨迹 | $(s_0,a_0,o_1,s_1,a_1,\ldots)$，包含交互和结束奖励 |
| $R_x(\tau)$ | 标量 | 外部 Verifier 给出的任务奖励（通常二值） |
| $D_R$ | 数据集 | 当前策略在目标/参考 Harness 下的带奖励轨迹；用于估计目标奖励梯度 |
| $D_H$ | 数据集 | 候选训练期 Harness 生成、转换和验证后的监督数据 |
| $L_H$ | 损失函数 | 候选数据上的 SFT/动作预测损失 |
| $J$ | 目标函数 | 当前模型在固定参考环境上的**期望**奖励 |
| $g_R$ | 向量 | $\nabla_\theta J$，奖励上升方向 |
| $g_H$ | 向量 | $\nabla_\theta L_H$，SFT 损失上升方向；SGD 真更新是 $-g_H$ |
| $U(H)$ | 标量 | $-g_R^\top g_H$，小步 SGD 下的局部学习方向代理 |
| $b$ | 基线 | 与当前采样动作独立的奖励基线，用于降低 REINFORCE 方差 |
| $A(\tau)$ | 优势 | 简化为 $R(\tau)-b$ |
| $\eta$ | 正标量 | 单个局部 SGD 步长 |
| $\mathcal B$ | 预算 | Rollout、Token、反向传播 FLOPs、教师调用与 GPU 时间的总约束 |
| $\hat{\ }$ | 估计符号 | 有有限采样误差的估计值，例如 $\hat g_R$ |

### 3.2 从不可微 Verifier 奖励计算 $g_R$

定义参考部署策略的期望奖励：

$$J_{\rm serve}(\theta)=\mathbb E_{x\sim\mathcal D_{\rm ref},\,\tau\sim p_{\theta,H_{\rm serve}}(\cdot\mid x)}[R_x(\tau)].$$

Verifier 通常不能反向传播，但可使用 log-derivative trick。假设环境初态分布及状态转移不显式依赖 $\theta$，模型仅通过动作概率影响轨迹，则：

$$\nabla_\theta J_{\rm serve}(\theta)=\mathbb E_\tau\!\left[(R(\tau)-b)\sum_{k\in\mathrm{student\ actions}}\nabla_\theta\log\pi_\theta(a_k\mid s_k,H_{\rm serve})\right].\tag{1}$$

重要解释：

1. **不是对 Verifier 代码求导**。Verifier 只提供 $R$；梯度来自模型**生成动作的对数概率**。
2. 对工具返回、数据库状态文字、外部 Judge 的输出**不**计策略梯度；仅计算学生自己采样的动作 Token。
3. 二值奖励稀疏，(1) 方差可能非常大。尤其全部 $R=0$ 或所有组内奖励相等时，GRPO 组内优势难以提供有用信号。
4. 参考 $D_R$ 应来自当前 $\theta$ 和目标 $H_{\rm serve}$；旧模型离策略日志不可被当作当前策略的无偏采样（除非正确处理重要性权重与支持集）。
5. 如果直接复用 GRPO 的 surrogate loss 梯度，需要明确称为“**与当前 RL 优化器更新对齐**”，**不能**未经证明称为真实 $\nabla J$。裁剪、KL 正则、组内归一化都改变梯度目标。
6. 参考集需要与候选监督的任务场景做隔离，防止同源样本产生虚假的正向内积。

**工程路线**：使用当前模型的 HF/PEFT 权重，在完整上下文下 teacher forcing 计算实际生成动作的 log-prob sum；使用 `torch.autograd.grad` 获得 LoRA 参数梯度；按轨迹优势加权并聚合。无须更新权重。

### 3.3 计算候选数据梯度 $g_H$

每个候选 Harness 的真实交互产生原始轨迹，经过失败定位、环境回滚、合法动作重放与统一目标环境转换，得到监督样本 $(\tilde s_j,a_j^*)$。定义：

$$L_H(\theta)=-\frac{1}{N_H}\sum_{j=1}^{N_H}\frac{1}{T_j}\sum_{u=1}^{T_j}\log p_\theta(y_{j,u}^*\mid\tilde s_j,y_{j,<u}^*),\tag{2}$$

$$g_H=\nabla_\theta L_H(\theta).\tag{3}$$

- $T_j$ 是样本目标动作 Token 数；每条动作序列先做长度归一化，防止很长的代码被不成比例地加权；需要在主实验固定规范，并额外报告 token-weighted 消融。
- 训练标签**必须是学生在 $H_{\rm serve}$ 正常可用信息下合法生成的动作**。如果某动作只能依靠训练期隐藏答案才能决定，该样本剔除或拆成“先查询信息”的合法动作。
- 成功或纠错轨迹应尽量包含学生访问过的状态，避免完整强教师模仿带来状态分布不匹配。
- 只计算 SFT 梯度，不执行 `optimizer.step()`。对 4B 模型的全部梯度并不免费；优先在预先指定的 LoRA 参数子空间计算。

### 3.4 局部学习效用和边际干预价值

使用一次 vanilla SGD 小步更新：

$$\theta'_H=\theta-\eta g_H.$$

泰勒一阶展开：

$$J_{\rm serve}(\theta'_H)-J_{\rm serve}(\theta)\approx-\eta\nabla_\theta J_{\rm serve}(\theta)^\top g_H.$$

于是定义**初版代理**：

$$\boxed{U_{\rm VALU}(H;\theta)=-g_R^\top g_H.}\tag{4}$$

基于同一失败状态集合的候选修改，与旧 Harness 配对比较：

$$\boxed{\Delta U(\delta H;\theta)=-g_R^\top[g_{H\oplus\delta H}-g_H].}\tag{5}$$

- $U>0$：仅表明在当前位置、理想的足够小 SGD 更新下，一阶项方向有利于 $J$。
- $U<0$：仅表明局部一阶项可能不利；真实值存在噪声、二阶项与环境分布偏差。
- $U$ **不是**成功率点数、不是“200 步后预测性能”，且不同参数化/LoRA 子空间的数值不可直接跨实验比较。
- 为防止候选仅通过梯度范数取胜，要同时报告 $-\cos(g_R,g_H)$、$\|g_H\|$、按固定真实训练步长标度的方向导数、以及最终性能；余弦只能看方向，不代表实际更新增益。

### 3.5 在适当条件下的改进界

若 $J$ 在当前邻域对 $\theta$ 的梯度是 $L$-Lipschitz 且 $g_R$ 是**真实**梯度，则：

$$J(\theta-\eta g_H)\ge J(\theta)-\eta g_R^\top g_H-\tfrac{L\eta^2}{2}\|g_H\|^2.\tag{6}$$

所以，只要 $U(H)>\frac{L\eta}{2}\|g_H\|^2$，这个**单个 SGD 步**的下界为正。但 $L$ 未知、$g_R$ 估计有误、训练优化器可能是 AdamW、多步更新非线性，因此**不能**据此宣称实际完整训练具有保证。对于 AdamW，应使用局部预计更新 $d_H$ 而不是直接 $-g_H$：

$$U_{\rm opt}(H)=g_R^\top d_H,$$

其中 $d_H$ 由当前优化器状态和候选梯度推得；该变体作为消融/后续改进。

### 3.6 估计误差、方差与可信决策

设 $\hat g_R=g_R+\epsilon_R$，$\hat g_H=g_H+\epsilon_H$。内积误差含：

$$\hat U-U=-\epsilon_R^\top g_H-g_R^\top\epsilon_H-\epsilon_R^\top\epsilon_H.$$

这意味着不能只报告单个梯度内积分数；必须评估随机种子和 Rollout 子集导致的变动。可在任务组层面执行 bootstrap，估计 $\Delta U$ 的置信区间，或者使用不同参考数据批次计算排序一致率。实验中**不得**将 200 条相关轨迹当作 200 个独立场景。

候选选择的保守基线规则：在执行/安全/预算约束下，只有当 $\Delta U$ 在独立参考分组上符号较稳定（阈值作为开发集超参预先确定）才偏好新候选；否则保留 Pareto 候选而非过早淘汰。

### 3.7 干预是离散程序修改，不对 Harness 求梯度

$H$ 包含文本、代码、Hooks、控制流，通常不是连续可微参数。候选由 GEPA/Meta-Agent 在受限改动空间提出；梯度仅用于评估**该修改产生的训练数据对当前模型的局部影响**。优化为：

$$\delta H_t^*=\arg\max_{\delta H\in\mathcal A_{\rm legal}}\Delta U(\delta H;\theta_t)$$

subject to：执行合法性、安全与无数据泄漏约束、候选自身成本上限、最低任务执行能力，以及必要的统计稳定性。长期迭代：

$$H_{t+1}=H_t\oplus\delta H_t^*,\qquad \theta_{t+1}=\mathrm{Train}(\theta_t,D_{H_{t+1}}).$$

每轮模型更新之后**重新估计**参考梯度，避免拿旧梯度替新模型定义学习需要。

---

## 4. 端到端例子：AppWorld Venmo 多条件请求审批

> 本节中的人物、请求编号、伪 API、成功率和二维梯度数字均为**[示意]**。AppWorld 确实包含 Venmo 等模拟应用及多步骤 API 任务；具体 API 参数以安装后 `api_docs/` 为准，严禁将本文伪函数直接当作官方接口。

### 4.1 任务与初始失败

用户：**“批准本月来自我室友的所有 Venmo 收款请求，不要批准其他人或其他月份的请求。”**

模拟待处理请求：

| ID | 发起者 | 室友？ | 月份 | 正确动作 |
|---|---|---|---|---|
| 101 | Alice | 是 | 本月 | 批准 |
| 102 | Bob | 是 | 本月 | 批准 |
| 103 | Charlie | 否 | 本月 | 不批准 |
| 104 | Alice | 是 | 上月 | 不批准 |

初始学生 $M_{\theta_0}$ 在 $H_0$ 下做出错误的多条件筛选：

```python
# 教学伪代码，不是 AppWorld 官方接口
requests = get_payment_requests(month="current")
for req in requests:
    approve_request(req.id)  # 漏掉“是否室友”的条件
```

该动作会错误处理 103。官方离线 Verifier 根据目标数据库状态判任务失败。**但训练期在线 Hook 不可拿官方隐藏答案逐项告诉学生正确 ID**；它只能用用户公开的约束、学生正常可查询的工具信息、静态合法性规则等生成反馈。

### 4.2 创建原子化候选

在相同模型、相同基本 API 与任务状态下，比较：

| Harness | 干预 | 模型是否需自行修复？ | 重要风险 |
|---|---|---|---|
| $H_0$ | 原始提示与工具输出 | 是，可能不能修复 | 基线 |
| $H_A$ | Hook 自动过滤不符合条件的操作 | 否/很少 | 任务通过不等于学生学会 |
| $H_B$ | Hook 阻止潜在违规操作，仅返回“需要检查时间和室友身份” | 是 | 反馈不可泄漏隐藏正确答案 |
| $H_C$ | 返回完整正确代码 | 基本否 | 学生照抄；强教师蒸馏混杂 |

**注意**：并不是理论上预设 $B$ 必然最好。也可能 $A$ 通过可验证监督转换得到高质量数据，或 $B$ 造成无效重试而更差。

### 4.3 配对重放，具体改变什么

从**训练划分**中选出 30–50 个包含多条件筛选错误的真实失败状态。对每个状态 $s$：

1. 保存任务 ID、数据库 checkpoint（若可用）、当前消息历史、模型检查点哈希、采样种子和完整 API 观测。
2. 恢复到同一个决策边界，分别装载 $H_0,H_A,H_B,H_C$；在公共前缀尽可能一致的前提下进行局部继续采样。
3. 记录每个分支的学生动作、Hook 反馈、实际数据库修改、最终 Verifier 结果、模型是否自行提出有效修复。
4. 对有效候选使用正常任务状态重放验证，而不是将教师改过的某个动作硬接回旧轨迹、假装后续状态没变。
5. 若 checkpoint 只恢复了数据库，没有恢复 Python 解释器局部变量或对话历史，应选择**从初始状态重新执行公共前缀**，或者停止该配对样本；不得伪造可重现状态。

假设一条 $H_B$ 轨迹：

```text
[User] 批准本月来自室友的请求。
[Student] 查询本月请求；尝试批准所有请求。
[Hook] BLOCKED: 当前操作没有核实所有用户指定条件。
       请检查月份和发起人与室友关系。需要时先查询应用数据。
[Student] 需要先拿室友列表。
[Student code] roommates = get_roommates()
[Tool] Alice, Bob
[Student code] for r in requests:
                   if r.sender in roommates:
                       approve_request(r.id)
[Offline verifier] success=1
```

**“训练期纠错反馈”和“验证后监督”是两种不同对象**：训练期轨迹中的正确操作出现于收到 Hint 之后；部署时未必有 Hint。必须实施下一步转换。

### 4.4 Feedback-to-Supervision Conversion（不可跳过）

目标是将临时教学干预激发的可验证动作转换为**固定部署 Harness 可用的动作监督**。

以刚才的动作序列为例，部署状态 $s_0$ 尚无室友名单。不能在 $s_0$ 直接监督“批准 101/102”，因为合法可用信息不足。正确做法：

- 样本 1：正常用户要求 + API 文档 → 目标动作为“调用查询室友列表工具”。
- 样本 2：正常用户要求 + 室友列表 + 待处理请求 → 目标动作为“同时检查时间、室友身份后调用批准 API”。
- 分别在目标部署 Harness $H_{\rm serve}$ 下验证这些动作可执行，并重新完成任务。
- 训练监督 mask 仅覆盖 Assistant 动作 Token；不监督工具结果，也不把真实离线评分结果写进输入。

每条样本至少要有来源 `source_task_id`、`source_harness_hash`、`intervention_id`、`original_state_hash`、`target_context_hash`、`target_action`、`validated_under_serve`、`leakage_check`、`conversion_reason`。不通过验证的样本应剔除并统计剔除率。

应建立三种对照：

1. **原始提示监督**：只看成功轨迹，用各 Harness 原有上下文训练；
2. **统一转换监督**：全部转换至 $H_{\rm serve}$，测模型真正内化能力；
3. **Oracle 教师纠错**：在相同失败状态上给所有 Harness 都额外的专家纠正标签，检验 LOHI 的收益是否只是“谁有更多标签”。

对 $H_A$ 的自动恢复轨迹，也可使用相同教师纠错流程构造监督。**不能**把 $H_A$ 缺少学生自主修复标签当作算法的必然优势；必须提供统一教师预算基线。

### 4.5 计算奖励目标方向 $g_R$（与候选数据分开）

在当前 $\theta_0,H_{\rm serve}$ 下，使用**不同于候选训练数据的参考任务**得到带奖励的轨迹 $(\tau_i,R_i)$。只需要完整轨迹及可计算动作 log-prob 的开源模型；不需要对 Verifier 求导。

简化二维数值：[示意]

| 参考轨迹 | $R_i$ | $q_i=\sum_k\nabla\log\pi(a_k\mid s_k)$ | 基线 $b$ | $(R_i-b)q_i$ |
|---|---:|---|---:|---|
| 1 | 1 | $(0.5,0.0)$ | 0.5 | $(0.25,0)$ |
| 2 | 0 | $(-0.3,-0.2)$ | 0.5 | $(0.15,0.10)$ |
| 3 | 1 | $(0.3,0.4)$ | 0.5 | $(0.15,0.20)$ |
| 4 | 0 | $(-0.5,0.2)$ | 0.5 | $(0.25,-0.10)$ |

平均得：

$$\hat g_R=(0.20,0.05).$$

**真实训练时**二维值扩展为 LoRA 参数张量组成的高维向量，不能从 reward=1/0 的统计直接得到；必须对真实动作 log probability 做反向传播。若使用不同状态的 group baseline，检查该基线与当前动作的独立性，以及优势标准化对估计量的影响。

### 4.6 计算候选监督梯度 $g_A,g_B$

将转换后的数据分别输入同一份 $\theta_0$ 模型，计算式 (2) 并反向传播，但**不更新**。二维示意：

$$g_A=(+0.10,+0.20),\qquad g_B=(-0.40,-0.10).$$

这表示：如果做一次 SGD，A 对应的参数更新约为 $(-0.10,-0.20)$，B 对应为 $(+0.40,+0.10)$（略去学习率），而真实奖励上升方向为 $(+0.20,+0.05)$。

### 4.7 计算局部效用与边际差异

$$U(A)=-(0.20\times0.10+0.05\times0.20)=-0.030,$$

$$U(B)=-[0.20\times(-0.40)+0.05\times(-0.10)]=+0.085.$$

所以 $\Delta U(B,A)=0.115$；这**仅**表示示意梯度中的 B 局部更新方向更有利。**不代表** B 的执行成功率、训练后成功率或训练完成百分比。实际判断必须加上方差、候选有效样本数量、配对执行表现、成本和后训练验证。

### 4.8 Harness 优化器收到什么反馈

不要把原始百万维梯度交给 Meta-Agent。将结果整理为：

```yaml
candidate_id: feedback_filter_v2
base_harness: feedback_filter_v1
model_checkpoint: qwen4b_round0
failure_group: missing_conjunctive_filter
paired_state_count: 40
verified_student_repairs: 21
converted_supervisions: 18
leakage_rejections: 3
execution_success_rate: 0.72
utility_delta_estimate: 0.014  # 示例，单位不是成功率百分点
utility_confidence: uncertain
extra_gpu_seconds: 190
extra_llm_tokens: 12400
recommendation: retain_for_comparison
reason: >
  将完全自动过滤改为合法约束反馈，增加学生参与的修正动作。
  局部训练效用方向积极，但置信区间仍宽；下一轮应在独立任务组验证。
```

反馈必须包含**归因**（改了哪里、哪个错误类别）和**不确定性**。Meta-Agent 据此建议“反馈由完整答案改为约束类别”，而不是泛泛地说“生成更好数据”。

### 4.9 正常训练与下一轮 RSI

完成候选筛选后，**只对所选方案执行正常一次模型后训练**：

$$\theta_1=\mathrm{SFT}(\theta_0,D_{H^*_1}),$$

然后固定 $H_{\rm serve}$ 在独立任务集评测 $J(\theta_1,H_{\rm serve})$。若首轮学会了多条件筛选，下一轮模型失败可能转向跨应用信息查找，于是 LOHI 应提出不同类型反馈并计算新的 $g_R(\theta_1)$。这才是模型与训练期 Harness 的协同进化，而不是反复给同一批错误加提示。

---

## 5. 算法架构与实现契约

### 5.1 推荐系统划分

```text
AppWorld task + current checkpoint theta_t
    |
    v
Student Agent / Serving Harness (frozen target)
    |  normal rollouts + verifier rewards
    +--------------> Reward Reference Pool --> Gradient Evaluator: g_R
    |
    v
Failure Ontology + State Replay Queue
    |
    v
GEPA / Meta-Agent (atomic intervention proposer)
    |  H_t -> H_t + delta H (prompt / feedback / recovery)
    v
Paired Counterfactual Runner
    |  same task state, legal tool observations, different H
    v
Verified Trajectory Converter (target action space)
    |  D_H
    +--------------> SFT Gradients: g_H
    |                              |
    +------------------------------+--> U, delta U, uncertainty, cost
                                       |
                                       v
                         Constraint-aware Candidate Selector
                                       |
                                       v
                         Normal SFT/RL training on selected H
                                       |
                                       v
                        theta_(t+1), new errors, next round
```

### 5.2 核心类与数据契约（建议）

```python
@dataclass
class EpisodeTrace:
    task_id: str
    scenario_id: str
    dataset_split: str
    model_ckpt_sha: str
    harness_sha: str
    seed: int
    messages: list        # full model-visible messages
    assistant_turns: list # token ids + masks + sampling config
    tool_calls: list
    tool_observations: list
    reward: float
    state_checkpoint: str | None
    failure_tags: list[str]
    generated_tokens: int
    wall_seconds: float

@dataclass
class Intervention:
    intervention_id: str
    operator: str          # EDIT_FEEDBACK / EDIT_RECOVERY / EDIT_OBSERVATION
    preconditions: dict
    code_or_text_patch: str
    allowed_data_sources: list[str]
    parent_harness_sha: str

@dataclass
class SupervisionDatum:
    source_task_id: str
    source_intervention_id: str
    original_state_sha: str
    target_prompt_tokens: list[int]
    target_action_tokens: list[int]
    loss_mask: list[int]
    verified_in_target_harness: bool
    contains_hidden_information: bool
    token_count: int

@dataclass
class CandidateScore:
    harness_sha: str
    paired_tasks: int
    execution_success: float
    valid_supervision_count: int
    grad_alignment: float | None
    alignment_ci: tuple[float, float] | None
    trainable_rate: float
    generation_cost: dict
    acceptable: bool
```

必须通过 `model_ckpt_sha`、`harness_sha`、环境镜像/数据版本和随机种子固定实验身份。部署 Harness 和训练 Harness 的消息模板不得无意混用。

### 5.3 Harness 原子编辑空间

**V0 建议严格限制三个算子**：

1. `EDIT_FEEDBACK`: 只有“无提示 / 约束类别 / 机制提示 / 完整答案（对照用）”四级反馈；允许改触发条件和信息粒度。
2. `EDIT_RECOVERY`: 错误后“自动恢复 / 学生重试 / 学生重试后超时回退”等合法策略，固定最大次数和资源预算。
3. `EDIT_OBSERVATION`: 合法 API 错误码、用户约束摘要、允许的工具返回截断/结构化；不得注入 ground truth。

**V0 不允许**：新增拥有任务答案的直接求解工具、修改官方评测器、修改工具权限、读取隐藏验证程序、调用额外未经记录的专家、跨任务直接访问答案数据库。

对于 AppWorld，Hook 可以位于执行边界的“候选动作检查 → 合法错误反馈 → 学生再次决定动作”之间。需要区分读取工具公开返回数据与偷偷读取后端数据库；后者会作弊性扩大 Agent 权限。

### 5.4 配对重放的正确实现

1. 首选任务初始状态重放；中间快照只在环境支持并可同步恢复上下文的情况下使用。
2. `world.save_state()` / `world.load_state()` 是 AppWorld 环境的研究工具；它**不能**被设计为正式学生 Agent 随时撤销现实业务操作的能力。
3. 所有候选必须使用同一公共前缀或明确标记为“仅共享任务初态”；当修改导致历史状态不兼容时，不能宣称是同状态反事实。
4. 相同随机种子有助于降低方差，但 LLM 随 Prompt 改变时不保证 Token 采样路径配对一致；统计单位应以任务/场景为主。
5. 对数据库副作用使用独立沙箱；没有恢复的副作用不得跨候选污染。

### 5.5 梯度计算原则

- 固定学生 checkpoint，在**同一 LoRA 参数坐标系**计算 $g_R,g_H$；初始化 LoRA 时关注部分矩阵初始梯度为零、尺度和秩对分数的影响。
- $g_R$ 来自独立的奖励参考轨迹；$g_H$ 来自候选转换监督，不是原始工具输出。
- 真正的模型输出包括完整代码/动作 Token；动作 log-prob 应基于**模型实际生成时的 prompt 和 tokenization**重新计算。记录截断、终止符、采样温度等。
- `torch.autograd.grad` 或等价功能，不执行 optimizer.step；避免一边计算候选一边意外更新参数。
- 避免拼接巨大梯度：可按张量累积内积，或以固定投影得到低维梯度表示；但随机投影引入近似误差须单独验证。
- 训练期 Batch 与参考任务的数据量、难度分布、Token 权重都要固定或记录。高梯度范数不是天然高价值。
- 记录 BF16/FP32 的梯度数值差异；可用 FP32 累计 dot product。

### 5.6 评价逻辑简化伪代码

```python
# 研究逻辑伪代码，非直接可运行库调用。
# 重要：不能把 test 参与候选评分。

for t in range(max_rsi_rounds):
    D_R = collect_reward_rollouts(
        theta_t, H_serve, ref_task_ids, budget=ref_budget
    )
    g_R = estimate_reward_gradient(theta_t, D_R)

    failures = collect_or_read_failures(theta_t, H_t, train_tasks)
    proposals = propose_atomic_edits(H_t, failures, prior_learning_feedback)
    candidate_records = []

    for edit in proposals:
        H_candidate = apply_and_smoke_test(H_t, edit)
        paired = paired_replay(failures, H_t, H_candidate, fixed_budget)
        D_H = convert_to_target_supervisions(
            paired, H_serve, hidden_answer_guard=True
        )
        if not enough_valid_data(D_H):
            candidate_records.append(reject_candidate(...))
            continue
        g_H = sft_loss_gradient(theta_t, D_H, update_weights=False)
        score = local_alignment(g_R, g_H)
        candidate_records.append(score_with_uncertainty_and_cost(...))

    H_next = select_constrained_pareto(candidate_records)
    # 只对选中的训练期 Harness 进行正常的一次后训练
    D_train = collect_verified_training_data(theta_t, H_next, train_tasks)
    theta_next = train_model_once(theta_t, D_train, fixed_training_budget)

    validate_pair_and_transfer(theta_next, H_next, H_serve, dev_tasks)
    if safety_or_regression_check_fails(...):
        restore(theta_t, H_t)
    else:
        theta_t, H_t = theta_next, H_next

# 完全锁定算法和超参数后才使用 test_normal / test_challenge
```

### 5.7 文件目录建议

```text
lahe/
├── README.md
├── docs/
│   ├── RESEARCH_SPEC.md
│   ├── PRIOR_ART.md
│   ├── DATA_LEAKAGE_POLICY.md
│   ├── EXPERIMENT_REGISTRY.md
│   └── FAILURE_ANALYSIS.md
├── configs/{models,benchmarks,harnesses,experiments}/
├── envs/appworld_adapter.py
├── agents/{student,replay,trajectory_schema}.py
├── harness/{config,intervention_ops,feedback_hooks,recovery_hooks}.py
├── data/{trace_store,converter,verifier_guard}.py
├── utility/{reward_gradient,sft_gradient,alignment,uncertainty,cost}.py
├── search/{gepa_adapter,proposer,selector}.py
├── training/{sft,rl}.py
├── evaluation/{exec_metrics,transfer_metrics,stats}.py
├── tests/
│   ├── test_state_restore.py
│   ├── test_gradient_sign.py
│   ├── test_reward_no_leakage.py
│   ├── test_supervision_legality.py
│   └── test_candidate_isolation.py
└── runs/   # ignore in Git; use manifest and artifact store
```

---

## 6. 资源调研：数据集、模型、Harness、开源仓库

> 以下资源在 2026-11-05 经公开页面交叉核查。开源仓库可能持续变化；**执行 Agent 必须记录 clone commit SHA、许可、环境与使用日期**。未明确许可的仓库不可默认可复制代码。

### 6.1 Benchmark 优先级

| 基准 | 推荐阶段 | 可验证方式 | 方法适配性 | 限制与决策 |
|---|---|---|---|---|
| **AppWorld** | 主实验 Phase 0–4 | 数据库状态、任务完成测试；可保存/加载状态 | 多步交互、真实工具反馈与纠错 | 首选，避免 Ground Truth 泄漏；API 实现、测试材料的许可/公开限制必须遵循 |
| **τ-bench / τ²-bench（固定版本）** | Phase 5 | 工具交互和领域任务评价，部分涉及语言行为断言 | 跨环境与对话形式验证 | 上游 2026 年新增 τ³/任务修复，**pin tag**，不同版本成绩不可直接比较 |
| Terminal-Bench | Phase 5 可选 | 终端任务验证 | 长程执行与恢复 | 环境创建、Rollout 成本偏高 |
| SWE-bench Verified / SWE-bench Lite | 后期拓展 | 代码补丁测试 | 与 HarnessAdapt-RL 直接对照 | 运行成本高；不适合作为首次复现实验 |
| WebShop | 备用小型预实验 | 环境奖励 | 易于快速验证局部反馈机制 | 有可能不足以覆盖复杂 Harness 机制 |

**AppWorld 官网与代码**：https://github.com/StonyBrookNLP/appworld 。公开 README 说明含 9 个模拟应用和 457 个 API；划分 `train`、`dev`、`test_normal`、`test_challenge`，原始 `ground_truth` 对 train/dev 可用、最终测试不可用；支持 `save_state()`/`load_state()`。官方明确提醒：不要将从加密 bundle 提取的代码/数据大段明文重新发布，这与模型泄漏有关。建议论文与开源仓库只公开**自己撰写的适配代码、脚本、样本哈希、聚合统计**及官方允许公开的元数据，不公开隐藏数据、解包内部源代码或测试答案。

**数据划分建议**：把 AppWorld `train` 进一步按场景分成 `train_gen`（构造训练数据）、`train_ref`（目标梯度参考轨迹）、`train_search`（搜索修改验证）。官方 `dev` 做开发期调参/模型选择；`test_normal/test_challenge` 在锁定算法后做最终测试。首选按 `scenario_id` 或场景族分组分割，避免同一情景的不同参数变体跨集合。建议初步 60/20/20，但实际数量要通过下载后统计，不能凭空填写。**只要场景不足就缩小搜索规模，不能牺牲分割独立性。**

**τ-bench 官方仓库**：https://github.com/sierra-research/tau2-bench 。仓库 2026 年已扩展至 τ³ 相关特性；若使用其当前版本，需记录领域与评分修订。建议 V1 先选择文本工具交互，如 airline、retail；不用一开始就做 voice 或 multimodal。

### 6.2 学生模型与对照

| 角色 | 初选 | 为什么 | 备注 |
|---|---|---|---|
| 主学生 | `Qwen/Qwen3-4B-Instruct-2507` | 4B、开源非思考模式、工具/代码能力可用；便于 LoRA 反向传播 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 |
| 同家族规模验证 | Qwen3-8B（请核对精确版本） | 验证规模变化 | 模板和思考模式必须控制 |
| 异家族验证 | 另一个许可清晰的 3B–9B 开源模型 | 排除 Qwen 专属表现 | 依据第一轮实验后再定 |
| 强教师/改进器 | 允许的强模型服务或本地强模型 | 失败诊断、提出干预、必要时局部纠错 | 显式统计 Token 与费用；非项目核心数据来源 |

**模型前置测试**：在正式选定前，固定 $H_{\rm serve}$ 运行代表性 train/dev 任务，确认既存在可解释的失败，也存在可执行的正确恢复。若成功率全零，REINFORCE 方差很高；若接近饱和，没有学习空间。首版可优先对中等难度错误类别做机制分析，但最终需报告完整任务分布，避免只报有利子集。

**建议起始训练参数（不是最优结论）**：BF16，LoRA rank 16（再试 32），8K context，梯度累积和 checkpointing，最大 Agent Turn 15–20，固定合理采样温度（探索与最终评测的温度分别预先写入配置），每个正式 SFT 配方相同的优化器、学习率、总有效 Token 预算、训练种子（至少 3 个）；如截断比例高才增加上下文。不要因候选某一组生成更长动作而无意使其有更多训练梯度。

### 6.3 推荐 Harness 底座

**首选：AppWorld 官方 Simplified ReAct Code Agent**

- 仓库：https://github.com/StonyBrookNLP/appworld
- 官方配置含 `simplified_react_code_agent`、`simplified_full_code_agent`、`simplified_function_calling_agent`。
- 建议以 `simplified_react_code_agent` 为主：容易定位“生成代码 → Hook 检查 → 环境执行 → 工具观测 → 下一步生成”的循环。
- 新增 `InterventionMiddleware`、`TraceRecorder`、`ReplayRunner`，而不是换成另一套大型 Agent 系统。
- 不依赖未经核实的内部文件路径；执行 Agent 应安装仓库后检查真实入口、配置与版本，生成自己的 API map。

**辅助参考：Harness-Zero**

- 仓库：https://github.com/metaevo-ai/harness-zero （公开页面显示 Apache-2.0）；论文：https://arxiv.org/abs/2609.24974
- 公开了 AppWorld 运行、轨迹审查、SFT 数据构建及训练期/部署期职责分离的实现；可参考 reviewer 对学生动作进行 PASS/REPLACE 和合法监督构造的流程。
- **不要**直接将其“审查学生、替换动作、蒸馏到模型”当作我们的新贡献；明确对照“没有主动干预搜索”的教师纠错。

**强相关但暂不作主底座：HarnessAdapt-RL**

- https://github.com/lingxiaotang/HarnessAdapt-RL
- GitHub README 明确项目作者代码尚未选定正式许可（license pending）；**目前只将论文和 README 当作方法参考，不直接复用未授权源码**。
- 其实现偏 SWE-bench 代码修复、RL 与工具 Hook，完整集成门槛高。

### 6.4 搜索器与训练器

**GEPA**：https://github.com/gepa-ai/gepa 。代码包含 `GEPAAdapter.evaluate(batch, candidate, capture_traces=...)`、`make_reflective_dataset(candidate, eval_batch, components_to_update)` 的接口，可以适配我们“执行与梯度评价结果 → 反思集 → 下一轮候选”流程。初期不用修改 GEPA 本身的搜索逻辑，把学习反馈做成明确字段即可。

**NICE**：论文 https://proceedings.mlr.press/v267/wang25bm.html ，代码 https://github.com/JTWang2000/NICE 。NICE 已经提出面向不可微任务指标、基于策略梯度的数据选择，**不提供现成的 AppWorld/Long-Horizon Harness 接口**；可参考数据影响估计，但新的科学贡献必须来自干预与生成机制。

**LESS**：https://proceedings.mlr.press/v235/xia24c.html ；代码 https://github.com/princeton-nlp/LESS 。可参考 optimizer-aware influence、LoRA 梯度低维表示和变长文本处理。

**初期训练**：Transformers + TRL + PEFT。**后期 RL**：veRL（https://github.com/verl-project/verl ）或 Agent Lightning v1（https://github.com/microsoft/agent-lightning ）二选一。注意 Agent Lightning 2026 年 v1 已大幅改造，不能照搬 v0.x 教程；veRL AgentLoop API 也可能随版本更新。

### 6.5 推荐先阅读/检查的实际入口

| 资源 | 执行 Agent 的核查任务 | 必须产出 |
|---|---|---|
| AppWorld README/安装 | 确认 `appworld install`、`download data`、`verify tests/tasks`、Agent 配置名 | `docs/APPWORLD_API_MAP.md` |
| AppWorld 状态恢复 | 验证 save/load 对数据库、运行中代码与消息历史的覆盖边界 | `tests/test_state_restore.py` + 失败日志 |
| Qwen 模型卡 | 模板、非思考模式、上下文、模型版本、许可 | `configs/models/qwen4b.yaml` |
| GEPA Adapter | `evaluate` 和反思数据格式，数值指标/Pareto 行为 | `docs/GEPA_INTEGRATION.md` |
| NICE/LESS | 复用哪些梯度计算方法、哪些尚不适合 Agent | `docs/GRADIENT_IMPL_NOTES.md` |
| Harness-Zero | 审查/转换目标动作与 AppWorld 执行 | `docs/DATA_CONVERSION_REVIEW.md` |
| HarnessAdapt-RL | 真实论文的 trainable rate、机制级技能、部署匹配、代码许可 | `docs/PRIOR_ART.md` |

### 6.6 安装与最小运行指令（执行前请核对版本）

```bash
# 示例：在单独隔离的 Python 环境中运行；按官方 README 核对版本
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install appworld
appworld install
appworld download data
appworld verify tests
appworld verify tasks

# 主框架：先 clone 并记录 commit；再根据其安装说明配置
# git clone https://github.com/StonyBrookNLP/appworld.git
# git clone https://github.com/gepa-ai/gepa.git
```

不要预设所有包在同一 Python 环境兼容；建议 AppWorld 服务、模型推理、训练梯度各自有可固定的环境文件。AppWorld 官方 README 有关于 `.bundle` 内容的特殊传播限制，执行者需首先阅读。

---

## 7. 分阶段实验计划（所有阶段都必须产出可交付文件）

### Phase 0 — 环境、日志与基线（优先级 P0）

**目标**：打通 AppWorld + Qwen3-4B + 固定 $H_{\rm serve}$，保证评估完整性。

**具体任务**：

1. 克隆 AppWorld 和模型，锁定 Git SHA、模型 revision、Python/CUDA/PyTorch/vLLM/Transformers 版本。
2. 跑官方 `verify tests`、`verify tasks`；记录环境/数据 hash。
3. 接入 Qwen 推理服务与 Simplified ReAct Code Agent；先跑 20–30 个 `train` 任务，再固定配置跑代表性 `dev`。
4. 保存每次 Assistant Token ID、messages、工具观察、采样参数、任务奖励、错误标签、成本。
5. 编写 `TraceRoundTrip` 测试：log-prob 重新计算时与相同模型/template 生成路径一致（允许浮点误差）。
6. 编写数据库重置与候选隔离测试；同一任务连续运行不得交叉污染。
7. 在不泄漏答案的前提下，统计失败构成并挑选首个目标错误类别。若未观察到稳定、可重放的错误，切换模型或错误类别。

**交付**：`baseline_results.csv`、`environment_manifest.json`、`trajectory_schema.json`、`failure_taxonomy.md`、`APPWORLD_API_MAP.md`、测试报告。

**验收**：可复现实验，工具结果与数据库状态正确，日志能重建动作 log-prob；错误状态能作为 Phase 1 输入。**本阶段不写论文性能结论。**

### Phase 1 — 手工原子干预的可学习性证据（P0）

**目标**：只测试 LOHI 的核心现象，不接 GEPA，不用 VALU 选候选。

**配置初值**：[工程建议] 3 种错误类型：缺少信息、多条件筛选、工具错误恢复。每类从训练任务选 30–50 个状态（实有数量不足则缩减），每个状态 4 个 Harness：$H_0,H_{\rm auto},H_{\rm hint},H_{\rm answer}$；可做 2 次局部采样并记录任务配对。

**过程**：

1. 定义四种 Harness 的唯一差异（保持工具接口、最大步数、核心系统指令不变）。
2. 每个失败状态在四种干预下可重放；记录学生是否主动生成正确修复动作。
3. 统一执行 Feedback-to-Supervision Converter，输出在 $H_{\rm serve}$ 下**可执行**的训练样本。
4. 记录“自主修复、教师代写、Hook 自动完成、合法性不充分、转换失败”等互斥原因。
5. 从同一个学生模型 checkpoint 出发，对每种数据训练：同一公共基础数据 + 相同 Token 预算的不同干预附加数据。对每种方案至少 3 个独立训练种子（资源不足时先做探索性 1 种子，正式结论必须扩充）。
6. 在冻结的 $H_{\rm serve}$ 与另外一个对应训练期 Harness 下分别测试，区分模型内化和运行时外部补偿。
7. 强对照：对所有 Harness 使用**同等专家纠错预算**补标签。此项防止“B 仅因多了标签”造成假阳性。

**Phase 1 关键输出**：

- 表 1：四种干预的配对恢复率、有效动作数、转换率、Teacher Token、GPU/Agent 成本；
- 图 1：固定部署 Harness 下的训练前后性能（独立训练种子，误差区间）；
- 图 2：按错误类型的收益，是否只有特定干预有效；
- 案例：真实合法修复、训练期答案泄漏风险、转换失败实例。

**Go/No-Go**：如果在匹配 Token 和教师预算后，无任何教学干预比统一教师纠错/简单成功轨迹有可重复收益，则**暂停 LOHI 的自动搜索**，先重定义数据生成机制。

### Phase 2 — VALU 的正确性、有效性与成本（P0）

**目标**：验证局部梯度是否能给学习导向 Harness 干预提供可用反馈。

**步骤 A：数学实现单元测试**

1. 用两维参数 toy policy 构造带奖励轨迹，手工验证 REINFORCE $\hat g_R$ 与 PyTorch 一致。
2. 对单条固定 SFT 样本，有限差分核对 $g_H$ 的符号与数值。
3. 检查 `U(H)=-g_R^Tg_H` 的符号约定、gradient ascent/descent 与训练优化器更新方向。
4. 当 $g_R=0$、全奖励一样、无合法监督、严重长度截断时，函数应返回不可评估状态，而不是强行选择候选。

**步骤 B：4B 模型梯度稳定性**

1. 在 `train_ref` 上采当前策略奖励轨迹，先 50→100→200→400 条逐步增加（只是探测范围，按有效梯度组调整）；
2. 任务/场景分组 bootstrap，报告参考梯度在不同重采样之间的余弦和规范化内积；
3. 计算候选 $D_H$ 的 LoRA SFT 梯度；候选间按相同的数据有效 Token 预算或另行报告自然规模；
4. 对比 $U$、余弦、SFT Loss、Trainable Rate、梯度范数、随机分数；
5. 记录反向时间/显存，确认评分不是比少量额外 LoRA 训练更昂贵；
6. 测 LoRA rank、参数选择（q_proj/v_proj vs q/k/v/o 等）、长短动作归一化对排序的影响。

**步骤 C：代理真值验证**

- **局部真值**：从同一权重对选出的少量候选做**一次/少量标准 SGD 更新**，再在独立任务验证集评估 $\Delta J$；重点验证梯度方向导数与局部真实变化，而不是一上来预测 200 步。
- **长期外推（仅诊断）**：在少量候选上做正常完整 LoRA，检查 $U$ 对最终收益的 rank correlation；**若关系弱，不视为理论失败，但不得用该评分承诺最终收益排序。**
- **公平预算**：候选梯度评价总 FLOPs、Wall time、Agent Rollout、Token、教师调用都计入成本。对照在相同成本下多采普通成功轨迹、更多 GEPA 搜索或更长正式训练。

**Phase 2 关键表**：局部效用排序的 Kendall/Spearman 相关、Top-1 selection regret、置信区间、评分 GPU 秒/候选、最终性能。还需按任务场景与随机种子拆开报告。

**Go/No-Go**：如果奖励梯度在有限预算下几乎随机、候选评分与一/少步真实更新没有统计关联，或成本远高于简单基线，**不得将原始内积作为主算法核心**；考虑优化器感知梯度、任务分层监督/优势分配，或转向纯反事实局部学习机会指标。

### Phase 3 — GEPA 自动教学干预搜索（P1）

**目标**：用 Phase 2 已验证的评价机制，不再靠人工挑选 Prompt。

**配置起点**：[工程建议] 每轮 3–5 个候选，仅允许一个原子算子修改；每轮固定总预算，局部 paired replay 代替每个候选 200 个完整任务。保留 Pareto 候选而不是简单加权分数最优。

**GEPA Adapter**：

- `evaluate(batch,candidate,capture_traces)`: 任务合法性检查、配对重放、监督转换、梯度效用、成本和置信度；
- `make_reflective_dataset(...)`: 输出失败类别、原始/新 Harness 差异、学生正确修复片段、无效样本原因、评分不确定性；
- `propose_new_texts`（可选）：限制候选为结构化 YAML 编辑，而不是自由更改所有代码。

**强基线**：GEPA-Execution（只用任务通过率）、GEPA-Trainable Rate、GEPA-Loss、GEPA-Random、GEPA-Gradient (不含 LOHI 反馈归因)、LOHI+VALU（完整）。

**目标**：在同等总成本下，不单看候选通过率，还要比较正式一次模型训练后**固定部署 Harness**的效果。

### Phase 4 — 真正的多轮模型–Harness 协同进化（P1）

**目标**：至少 3 轮 $(\theta_t,H_t)\to(\theta_{t+1},H_{t+1})$。初期仍用 SFT，确认有效后增加 GRPO。

**每轮**：当前学生产生新失败 → 参考奖励梯度更新 → Harness 受限候选进化 → 选中版本生成训练数据 → 固定预算后训练 → 评估新模型在旧/新/固定部署 Harness 下的表现 → 保存/回滚。

**实验组**：

1. 固定 Harness 只训练模型；
2. 固定模型只进化 Harness；
3. 执行成功率驱动的交替进化（WHALE/Co-Harness 风格）；
4. Trainable Rate 驱动的交替进化（HarnessAdapt-RL 风格）；
5. LOHI + 简单执行评价；
6. 原始候选 + VALU 选择；
7. **LOHI + VALU 完整方法**；
8. 完整方法但 $g_R$ 固定不随模型重算（验证动态信号必要性）。

**必须执行**：每次提升报告同时包含模型 checkpoint、Harness hash、训练数据哈希、预算与在冻结部署 Harness 的指标；如果只在新 Harness 下更好，明确标注为 system gain，而非 transferable learning。

### Phase 5 — 泛化、稳健性、论文级复现（P2）

- 第二模型规模或家族；
- 第二环境（优先固定版本 τ-bench）；
- 未见错误类型/组合工具/API 的分布变化；
- Trainable Rate、NICE 类数据选择、HarnessAdapt-RL 原理对照；
- 目标梯度计算开销和总预算敏感性；
- 长期遗忘、负迁移、训练–部署 Harness 不匹配；
- 至少三独立训练种子、任务级配对重采样、完整成本审计；
- 代码、配置、运行日志复现包（遵守 Benchmark 许可与数据泄漏约束）。

---

## 8. Baselines、消融、结果表模板和统计设计

### 8.1 主基线矩阵（统一模型、任务、训练/搜索成本）

| 实验 ID | 教学干预 | Harness 选择标准 | 后训练 | 要隔离的因素 |
|---|---|---|---|---|
| B0 | 无 | 无 | 无 | 初始 Agent |
| B1 | 无 | 无 | SFT | 单纯加模型训练预算 |
| B2 | 传统 Harness edit | 执行成功率 | 无 | Harness-only 增益 |
| B3 | 传统 Harness edit | 执行成功率 | 固定预算 SFT | execution-first + SFT |
| B4 | 传统 Harness edit | 可训练轨迹比例 | 固定预算 SFT | Trainable Rate 选择 |
| B5 | 传统 Harness edit | $-g_R^Tg_H$ | 固定预算 SFT | 单独采用学习价值评价（创新 1） |
| B6 | LOHI 干预 | 执行成功率/Trainable Rate | 固定预算 SFT | 单独使用干预（创新 2） |
| B7 | **LOHI 干预** | **VALU** | **固定预算 SFT** | 完整方案 |
| B8 | LOHI 干预 | 与 B7 等成本随机选候选 | 固定预算 SFT | 检验评分器是否胜于随机 |
| B9 | LOHI 干预 | VALU | 固定预算 SFT，但使用旧参考梯度 | 动态更新必要性 |
| B10 | LOHI 干预 | VALU | 固定预算 SFT，保留训练期反馈于部署 | 区分训练–部署适配和能力内化 |

每个组须明确：是否真正更换了部署 Harness；是否拥有额外教师；每个样本是否只有一次有效 action 监督；是否等总 Token、等训练 optimizer steps、等 search Rollout、等 GPU/LLM 费用。**不允许比较“方法多跑了模型，但 baseline 不被允许使用同等预算”。**

### 8.2 与最新相邻论文的比较方式

- **NICE**：选择已经存在的数据、对不可微指标计算影响。我们的核心必须在生成机制而非复用其评分。
- **HarnessAdapt-RL**：机制级技能、Hook/Tool 进化，基于通过率或 trainable rate 选择；对照其 **trainable rate** 和动态 harness 更新，不能声称它没有考虑训练数据。
- **HarnessRL**：训练期的采样/指引/评价支架随着策略共同更新；对照“学到训练机制”与我们的局部可验证干预 + 迁移监督；其研究任务以 rubric-based open-ended RL 为主，不能简单做跨 Benchmark 绝对分数比较。
- **CoTrace**：数据来源与部署 Harness 的匹配。必须加入 target harness-matched SFT / mismatch 对照，确保不是仅靠版本匹配获得收益。
- **Yu et al. (附件)**：局部 on-policy correction。如果我们只是纠正错误步骤，已是先例；新意需要来自“怎样选择/生成不同干预，并依据其局部学习效用引导演化”。
- **WHALE/Co-Harness**：已有模型/Harness 交替优化。可在统一 AppWorld 环境中实现其核心 alternating selection 作为基线，但不可未经说明把简化复现称作原论文完整方法。

### 8.3 核心指标定义

| 指标 | 计算口径 | 优先级 |
|---|---|---|
| Task Goal Completion (TGC) | 采用官方 AppWorld 统计接口 | 主要 |
| Scenario Goal Completion (SGC) | 采用官方场景级统计接口 | 主要 |
| $\Delta J_{\rm serve}$ | 新旧模型在**同一部署 Harness**下目标任务平均奖励差 | **主研究指标** |
| $\Delta J_{\rm pair}$ | 联合更新后的模型 + Harness 相比之前性能提升 | 次要 |
| Conversion Yield | 通过合法性验证的监督样本 / 原始候选轨迹或状态 | 机制指标 |
| Student-repair Rate | 被阻止错误后，学生真正输出有效恢复动作比例 | 机制指标 |
| Trainable Rate | 满足选定训练流程输入/奖励条件的轨迹比例 | 强基线指标 |
| Local Alignment | $-\hat g_R^T\hat g_H$ 及对应归一化版本 | 方法指标 |
| Rank Correlation | 与独立验证的小步/完整训练收益比较 Spearman/Kendall | 验证指标 |
| Selection Regret | 同预算已评估候选的最佳真实收益 - 评分所选的真实收益 | 选型指标 |
| Cost-normalized Gain | 真实增益 / 总 GPU 秒、Rollout、Token 等 | 部署价值 |
| Regression Rate | 在既有通过的任务上，后续版本失败的比例 | 持续学习指标 |

**避免常见错误**：

- `+3%` 是相对变化还是 `+3 pp`（百分点），必须统一写法。
- 对成功率 85% 的 Harness，提升空间只有 15pp；不能仅用训练增益比较其数据价值，需对比训练后的**最终绝对表现**及固定部署 Harness 下的能力变化。
- 提高训练成功率不等于模型内化，必须评价去掉教学提示后的 checkpoint。
- 任务多次随机采样是同一 checkpoint 的推理方差，**不等于**三次独立微调种子。

### 8.4 统计和可信实验标准

1. 预注册主要指标与样本划分：Phase 1 的 $\Delta J_{\rm serve}$，Phase 2 的局部代理排序一致性，Phase 3/4 的同预算 $\Delta J_{\rm serve}$。
2. 使用相同 `task_id` 做配对实验，置信区间按 task/scenario 聚类 bootstrap；对于同 checkpoint 多次采样，不能直接当作完全独立任务。
3. 训练使用不同随机种子和完整训练运行重复；至少报告均值、标准差/置信区间及单个种子结果。
4. 对候选搜索进行多重选择偏差分析：重复试验中的最优候选可能只是偶然高分。独立 Train-Search/Dev 验证，不能重复查看 test。
5. 对梯度评分，至少报告奖励全 0 / 全 1 的任务比例、有效优势方差、参考梯度余弦一致性、LoRA 参数分组敏感性。
6. 对成本，记录模型推理 tokens、外部模型费用、GPU 秒、显存峰值、数据集创建/环境重置耗时，分别报告方法成本与研究验证成本。
7. 失败样本需要保留可审计的机制归因，但不得公开隐藏测试答案或私人用户数据。

### 8.5 论文级结果表模板（均留空，不得编造）

```text
Table A: Intervention mechanism and supervision yield
method | recovery_pass | student_repair | convertible | leak_reject | cost
H0     |              |                |             |             |
Auto   |              |                |             |             |
Hint   |              |                |             |             |
Answer |              |                |             |             |

Table B: Data utility under fixed serving harness
method | baseline J | after SFT J (3 seeds) | delta J | train tokens | teacher tokens
...

Table C: Utility proxy validation
proxy | corr(one-step) | corr(full SFT) | top1 regret | GPU seconds | stability
Pass rate
Trainable rate
SFT loss
Gradient cosine
VALU

Table D: Multi-round co-evolution
method | t0 | t1 | t2 | t3 | total rollouts | GPU hours | fixed-H transfer
...
```

---

## 9. 资源需求、成本与工程环境

### 9.1 资源规划（不是已测 GPU 消耗）

若可用 **8×A100 40GB**，可以分阶段复用，不需要开始就占满八卡。没有该资源时先使用单卡/双卡 Pilot，缩小序列长度与并发。

| 任务 | 合理起点 | 主要瓶颈 |
|---|---|---|
| Qwen3-4B BF16 推理 | 1×A100 40GB（低并发） | KV Cache、上下文长度 |
| Qwen3-4B LoRA SFT | 1–2×A100 40GB | 长序列激活、优化器与梯度检查点 |
| Qwen3-4B LoRA 梯度提取 | 1–2×A100 40GB | 前反向次数、序列长度、聚合梯度 |
| Qwen3-8B 级扩大验证 | 2 卡及以上依配置决定 | 模型/激活存储、通信 |
| 多轮 Agent RL | 4–8×A100 40GB 起的系统设计 | 训练–推理模型同步、沙箱并发、Rollout 长度 |
| AppWorld 沙箱 | 足够的 CPU、隔离进程/容器、SSD | 状态启动、数据库读写与任务隔离 |

**规划性 CPU/RAM/磁盘**：建议 16–32 核或以上、64–128GB RAM、数百 GB 至 1TB SSD 视 checkpoint 与轨迹保存策略决定。先通过 Phase 0 真实测试测算，而不是将此当作硬性最低配置。网络、API 和容器运行时需按机构环境限制调整。

### 9.2 计算预算的正确记账方式

定义：

$$C_{\rm total}=C_{\rm rollout}+C_{\rm teacher}+C_{\rm gradient}+C_{\rm train}+C_{\rm eval}+C_{\rm environment}.$$

分别统计：

- Rollout：任务数、轨迹数、总生成/输入 Token、耗时；
- Teacher：修改提议、错误分类、局部纠错的调用次数、价格和 Token；
- Gradient：一次参考梯度、每个候选 SFT 梯度的前/反向次数、GPU 秒及显存峰值；
- Training：最终正式 SFT/RL 使用的 GPU 秒、优化器步数和有效训练 Token；
- Evaluation：研究阶段训练后模型评测与方法真实执行时的必要评测必须**分开**；
- Environment：容器、数据状态恢复和数据库执行耗时。

对比时要报告 `same_rollout_budget`、`same_training_token_budget`、`same_total_compute_budget` 三种设定；如果某策略增加了大量候选评估，则必须提供“把相同成本用于普通训练/普通搜索”的基线。

### 9.3 关键工程效率优化（后做，不能牺牲正确性）

- 重用**当前 RL 正常训练已有**的带奖励轨迹和梯度计算（若确实可用）；否则额外参考梯度必须记账。
- 对同类候选使用共享的失败状态与公共执行前缀；仅局部执行差异部分。但不要把不合法状态拼成“成功轨迹”。
- Mini-batch 累积 $g_H$；对于内积可以逐张量累加，不必 materialize 巨大 flat gradient。
- 使用固定 LoRA 子空间/低维投影试验降本，但必须先验证评分排序不随投影随机种子剧烈变化。
- 只用少量代表性机制类别的真实错例做早期科研验证，再逐步扩容。
- 不要把“先跑一轮完整 GRPO 才能选 Harness”作为基础依赖；Phase 1/2 可以先用 SFT + 固定参考 reward trajectories。

### 9.4 不同资源条件下的降级策略

| 可用条件 | 实验计划调整 |
|---|---|
| 只有 1–2 GPU | 只做 AppWorld + 4B + 1 错误类别 + 3–4 手工干预 + Phase 2 toy 梯度与少量真实梯度；暂不 RL |
| 4 GPU | 3 错误类别、3 种独立 LoRA 种子、GEPA 小规模搜索；梯度分批计算 |
| 8×A100 40GB | 上述全部加上模型/环境扩展，具备探索多轮 RL 的条件，但仍需基于实测显存和服务配置 |
| 只有闭源模型 API | 无法获得标准参数梯度；应**暂停 VALU 原版**，改做可验证干预与仅基于前向 Loss/轨迹的代理；不能声称算出 $g_R$ |

---

## 10. 核心风险、失败模式和改道方案

| 风险 | 机制 | 预防/验证 | 必要时改道 |
|---|---|---|---|
| R1 梯度估计高方差 | 长程任务稀疏奖励，少量 Rollout | 任务组 bootstrap、有效优势率、梯度余弦稳定性 | 分层目标/更丰富但合法的奖励、优化器感知估计、仅用干预收益 |
| R2 过拟合代理分数 | Harness Optimizer 反复制造高内积、重复数据 | 分开参考任务和搜索任务、搜索次数记账、独立最终评测 | 约束搜索、限幅、选型保守阈值 |
| R3 教学提示依赖 | 训练在有 Hint 状态，部署无 Hint | 统一目标状态监督 + 固定部署 Harness 评测 | 研究训练期/部署期职责划分而非模型内化 |
| R4 隐藏答案泄漏 | Hook 读取 ground truth、完整任务解答或非授权 DB | 在线授权数据白名单与离线评分隔离 | 删除有关候选与污染数据，重跑实验 |
| R5 伪造反事实状态 | checkpoint 只恢复数据库，未恢复上下文/局部变量 | 任务初始状态重放、公共前缀一致性测试 | 不做中间态配对，仅做完整任务配对 |
| R6 所谓收益只是“多了老师” | B 比 A 多专家纠错或 Token | 同教师预算、统一纠错和固定数据量对照 | 将贡献聚焦于更少监督预算的效率 |
| R7 对某个错误类型过拟合 | 只在多条件筛选有提升 | 未见错误类别和任务族测试 | 收缩论断为局部机制，扩展时再泛化 |
| R8 只是数据选择变体 | 用 NICE 选更好的数据，与修改 Harness 无关 | 固定数据生成机制 + 选择对照、干预因果链 | 转向“交互机制如何改变学习机会”的科学问题 |
| R9 自动编辑破坏正常功能 | 改 Hook 引入副作用、工具不可用 | 结构化算子、API schema test、回滚、安全约束 | 限制只改反馈文本/类型 |
| R10 相同部署 Harness 与训练数据动作空间不兼容 | 专用工具只存在于训练期 | 动作合法性转换、共同工具接口 | 暂不优化新增工具，只优化反馈/恢复 |
| R11 Benchmark 污染 | 使用官方测试答案或解包程序学习 | 训练/开发/测试隔离、权限策略 | 清空受污染实验、重新划分与执行 |
| R12 相关论文完全覆盖贡献 | HarnessAdapt-RL、HarnessRL、NICE 等已近似做过 | 持续 Prior Art matrix、强基线比较 | 寻找更强的机制性问题，不能靠改名 |

---

## 11. 与近期工作的准确关系及推荐阅读顺序

> **注意**：这里只写公开原文可支持的方向与结论；不要把相邻论文的算法重新命名成自己的创新。优先阅读原始 PDF 和附录；README、博客仅作为工程辅助证据。

### 11.1 必读：直接覆盖本课题科学边界（优先级 ★★★）

| 工作 | 年份/链接 | 真实贡献/发现 | 我们要避开的重复、应做的比较 |
|---|---|---|---|
| **Yu et al., Co-Evolving Harnesses and Models** | 2026，https://arxiv.org/abs/2609.09134 | 强教师完整模仿在进化 Harness 下造成学生规划失配；局部 on-policy correction 改善组合 | 我们不能把局部纠错本身当新方法；需要研究受控干预选择与学习效用反馈 |
| **HarnessAdapt-RL / Training the Whole Agent, Not Just the Model** | 2026，https://arxiv.org/abs/2610.28069 | 机制级技能、工具/Hook 随策略更新；以 pass/trainable rate 选候选；SWE 环境 | **非常直接竞争**；必须对比 trainable rate、训练期学习信号生成与部署组件依赖 |
| **HarnessRL** | 2026，https://arxiv.org/abs/2610.26426 | 训练期任务采样、Rollout 指导、rubric 等接口共同演化；开放式 RL | 已覆盖训练期 Harness 联合演化；我们要聚焦可验证交互干预、目标梯度机制与迁移 |
| **CoTrace** | 2026，https://arxiv.org/abs/2610.10426 | Harness 数据来源匹配、版本路由、课程刷新与训练/部署一致性 | 强制做 Harness-matched 数据对照与 provenance 记录 |
| **Co-Harness** | 2026，https://arxiv.org/abs/2607.22688 | Harness 与模型权重交替进化、使用改进轨迹训练 | 交替训练不是创新；比较相同预算下的更新效果 |
| **WHALE** | 2026，https://arxiv.org/abs/2609.00196 | Harness 搜索和权重更新交替、切换策略和预算权衡 | 固定 alternation/简单 adaptive patience 是强基线 |
| **Harness-Zero** | 2026，https://arxiv.org/abs/2609.24974 | 通过训练期外部审查/重写将 Harness 行为蒸馏进模型 | 必须测试去掉训练期支架后是否真的保留能力 |
| **NICE** | ICML 2025，https://proceedings.mlr.press/v267/wang25bm.html | 利用策略梯度评价训练数据对不可微目标的影响 | 梯度奖励对齐是已知方法；本项目创新需来自 Harness 干预与新的经验生成 |
| **LESS** | ICML 2024，https://proceedings.mlr.press/v235/xia24c.html | 低秩梯度数据影响、optimizer-aware 与目标数据选择 | 低维梯度与优化器感知可参考，但非新意 |

### 11.2 必读：算法与理论支撑（优先级 ★★）

1. **Ross, Gordon & Bagnell, DAgger (2011)**：https://proceedings.mlr.press/v15/ross11a.html 。学生访问状态与专家演示分布不匹配导致 covariate shift；支持“尽量基于学生真实状态构造监督”的原则，但不直接证明任意可变 Harness 的性能保证。
2. **Lauffer et al., On-policy Expert Corrections (ICML 2026)**：https://proceedings.mlr.press/v306/lauffer26a.html 。多轮 Agent 学生状态与专家纠错的可行方法；与附件论文有共通点。
3. **GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning (ICLR 2026)**：https://arxiv.org/abs/2507.19457 ；代码 https://github.com/gepa-ai/gepa 。反思与 Pareto 候选搜索，适合作为我们受限离散编辑的实现框架。
4. **PAIRED: Unsupervised Environment Design by Regret (NeurIPS 2020)**：https://proceedings.neurips.cc/paper/2020/hash/985e9a46e10005356bbaf194249f6856-Abstract.html 。训练环境不必只追求易成功，可考虑可解而具有挑战性的学习情境。**仅作思想启发**，不能照搬其 regret 理论保证。
5. **ALP-GMM: Automatic Curriculum Learning for Deep RL (CoRL 2020)**：https://proceedings.mlr.press/v100/portelas20a.html 。从任务学习进度角度设计课程，与学习期 Harness 的动态性相关。
6. **Learning to Teach (ICLR 2018)**：https://www.microsoft.com/en-us/research/publication/learning-to-teach/ 。从学生最终学习结果出发优化教学策略，是宏观理论来源；我们的区别是在线 Agent 交互与受控执行机制。
7. **Policy Gradient / REINFORCE**：查阅标准强化学习教材和原论文/课程资料，推导 log-derivative trick、Baseline 无偏条件与高方差问题；**不要**直接对二值 Verifier 求导。

### 11.3 工程资料与开源项目（优先级 ★★）

| 项目 | 链接 | 用途 | 许可/风险 |
|---|---|---|---|
| AppWorld | https://github.com/StonyBrookNLP/appworld | 主环境、验证、状态保存、官方 Agent | 严格遵守 encrypted bundle 和测试数据传播规则 |
| GEPA | https://github.com/gepa-ai/gepa | 离散 Harness 受限候选搜索 | pin commit，接口可变 |
| NICE | https://github.com/JTWang2000/NICE | 奖励对齐数据估计参考 | 必须做 Agent 长轨迹适配 |
| LESS | https://github.com/princeton-nlp/LESS | 低维梯度和优化器感知 | 实现复杂度；保留纯内积基线 |
| Harness-Zero | https://github.com/metaevo-ai/harness-zero | AppWorld 轨迹、验证监督、训练/部署分离 | 可研究其 Apache-2.0 实现；须注明复用部分 |
| HarnessAdapt-RL | https://github.com/lingxiaotang/HarnessAdapt-RL | 强竞争方法和框架设计 | **作者代码尚未选定 license**，不能默认拷贝 |
| WHALE | https://github.com/krafton-ai/WHALE | 交替更新强基线 | 环境与任务可能不同 |
| veRL | https://github.com/verl-project/verl | 多轮 RL 训练 | 复杂，需要 AgentLoop 适配 |
| Agent Lightning v1 | https://github.com/microsoft/agent-lightning | 真正 Harness 下的 Agent RL | v1 与早期版本文档不兼容 |
| τ-bench 系列 | https://github.com/sierra-research/tau2-bench | 第二环境 | 固定 2026 年版本，避免 grading change |

### 11.4 最值得执行 Agent 完成的 Prior Art 差异表

在开始自动进化之前创建 `docs/PRIOR_ART.md`，逐篇回答：

- 它优化的是 **模型、Harness、任务采样、Verifier、训练数据** 中哪一部分？
- 候选根据什么接受：执行 pass rate、trainable rate、最终训练收益、奖励梯度、成本还是其他？
- 它是否显式将训练期反馈转换为**固定部署状态下**的正确动作？
- 是否在同一失败状态配对改变反馈/恢复方式？
- 是否研究**新增交互经验**的局部参数更新价值？
- 是否在完整训练预算下与不增加 Harness 搜索的方法公平对比？
- 是否已有开源可复现实验？可否合法复用？

不能只根据摘要写“我们首次……”。所有首次性声明都必须通过论文正文、附录和近期检索复核。

---

## 12. 执行 Agent 任务拆分与验收清单

### 12.1 推荐工作包（每个任务必须生成文件/可验证记录）

| Ticket | 优先级 | 具体任务 | 输入依赖 | 验收交付 |
|---|---|---|---|---|
| T00 | P0 | 精读附件、HarnessAdapt-RL、HarnessRL、NICE、CoTrace，完成差异矩阵 | 本文 & 文献 | `docs/PRIOR_ART.md`，每个结论有具体章节/链接 |
| T01 | P0 | 环境安装与 AppWorld 官方验证 | 官方仓库 | `environment_manifest.json`, 环境验证日志 |
| T02 | P0 | Qwen4B Agent 服务与完整日志 | T01 | 20–30 train 任务可重放结果 |
| T03 | P0 | 训练/参考/搜索任务场景隔离 | T01 | `splits_manifest.json`, 无跨场景 ID |
| T04 | P0 | 四种原子干预 + 状态恢复 | T02 | 配对重放 JSONL, 单测通过 |
| T05 | P0 | Feedback-to-Supervision 转换与泄漏检查 | T04 | `supervision_v0.jsonl` 和剔除原因统计 |
| T06 | P0 | 固定部署 Harness 下等预算 LoRA-SFT | T05 | 独立种子训练结果和成本 |
| T07 | P0 | toy REINFORCE / SFT 梯度单元测试 | 无 | `test_gradient_sign.py` 正确 |
| T08 | P0 | 真实 Qwen4B 的 $g_R$、$g_H$ 梯度 | T02,T03,T05,T07 | 梯度评分 parquet/npz + 运行成本 |
| T09 | P0 | 梯度稳定性、相关性、局部更新验证 | T06,T08 | 图表、置信区间、负结果分析 |
| T10 | P1 | GEPAAdapter + 受限搜索 | T04,T09 | 至少两轮候选搜索与审计记录 |
| T11 | P1 | SFT 多轮模型–Harness 协同进化 | T10 | 多轮曲线、模型/数据/Harness 哈希 |
| T12 | P2 | GRPO + veRL/AgentLightning | T11 | 固定总预算 RL 基线 |
| T13 | P2 | 跨模型/跨 Benchmark、完整消融 | T11/T12 | 最终测试与论文图表 |

### 12.2 从零开始的前五个行动（直接给执行 Agent）

1. **先不写训练算法**，从官方 AppWorld 环境获取数据、运行核查命令，确定 `simplified_react_code_agent` 的可编辑边界。
2. 在选定的 Qwen3-4B checkpoint 下生成一小批真实 train Rollout，保存动作 Token、消息和 Verifier 结果，列出常见失败。
3. 只挑一个错误类别，人工构造 $H_0,H_{\rm auto},H_{\rm hint},H_{\rm answer}$；执行配对重放，生成 `intervention_outcomes.csv`。
4. 写 Feedback-to-Supervision 转换器，证明不同干预生成的正确动作可在同一个 $H_{\rm serve}$ 下合法重放。
5. 用匹配的 Token 与教师预算，做**一次受控 SFT 机制实验**，先决定是否真的存在不同训练价值，再投入梯度评价和 GEPA。

### 12.3 每次实验必须写 Manifest

```yaml
experiment_id: pilot_filter_001
study_phase: 1
hypothesis: H1_H2
model:
  name: Qwen/Qwen3-4B-Instruct-2507
  revision: FILL_ACTUAL_REVISION
  checkpoint_sha: FILL
harness:
  base_hash: FILL
  candidate_hash: FILL
  target_serve_hash: FILL
environment:
  appworld_git_sha: FILL
  appworld_data_version: FILL
  image_hash: FILL
split:
  generation_task_ids_sha: FILL
  reward_reference_ids_sha: FILL
  search_task_ids_sha: FILL
  dev_task_ids_sha: FILL
seed:
  execution: [1, 2]
  training: [11, 22, 33]
budget:
  rollout_count: FILL
  input_tokens: FILL
  output_tokens: FILL
  gradient_gpu_seconds: FILL
  training_gpu_seconds: FILL
  evaluator_gpu_seconds: FILL
  teacher_tokens: FILL
  wall_seconds: FILL
results:
  pass_rate: FILL
  trainable_rate: FILL
  transferable_delta: FILL
  alignment_score: FILL
  confidence_interval: FILL
notes: FILL
```

### 12.4 交接给另一 Agent 时的指令模板

> 阅读本项目 `RESEARCH_SPEC.md`，不得把文件中的假设/示例数值当作实验结论。先检索并核验 `PRIOR_ART.md` 中最接近的 HarnessAdapt-RL、HarnessRL、CoTrace、NICE 和附件 Yu et al. 论文，列出重合与真正未解决之处。仅执行当前被分配的 Phase/Ticket，并提供：1）源码/版本和合法许可；2）实际运行命令；3）机器可读取的结果文件；4）统计与成本；5）失败样本与可信的负结果；6）明确下一个 Go/No-Go 决定。未经授权不要处理企业内部用户数据，不访问最终测试答案，不将隐藏评测逻辑泄漏进 Harness。不能仅以高 Reward 或高梯度内积宣布训练效果好。每完成一项 Ticket，更新 `EXPERIMENT_REGISTRY.md` 和 `FAILURE_ANALYSIS.md`。

---

## 13. 未决决策（需在最初研究阶段讨论，不要自行擅断）

1. **主优化目标**：只优化固定部署 Harness 下的模型能力，还是同时联合优化最终 Serving Harness？建议 V0 固定 $H_{\rm serve}$，避免与 CoTrace / HarnessAdapt-RL 的“配对优化”混淆。
2. **反馈 Hook 的在线权限**：允许访问哪些用户指令/公开 API/数据库字段来检查动作？必须列出明确白名单与审计代码。
3. **梯度参数子空间**：LoRA rank 16 与 target modules 的选择是否能稳定代表正式训练方向？考虑不同 rank 和 optimizer-aware 更新的敏感性。
4. **参考梯度数据来源**：在没有现成 RL 训练的初期，用当前模型额外采样奖励轨迹；若未来有 GRPO，只能说复用了其**优化器梯度信号**，不能未经校正称为精确 $\nabla J$。
5. **一条任务轨迹多个动作**：是对整条轨迹、单个决策点还是独立纠错段计算数据梯度？建议 V0 用验证过的局部动作，V1 扩展长轨迹。
6. **数据重复与增量贡献**：高质量监督可能仍冗余；需要控制任务场景多样性与梯度重复。
7. **高训练收益代理是否解释得通**：更高 U 是否与“模型自己决定”相关，还是仅与困难样本有关？要有等教师/等 Token 的专门实验。
8. **适用边界**：错误恢复、缺少信息、多条件筛选之外，是否适用于长程计划、上下文压缩、跨应用整合？必须分类型报告。
9. **安全与奖励投机**：Hook 只拦截错误但真实部署无 Hook，是否会导致表面成功而训练失败？如何防止 Meta-Agent 搜索到评测漏洞？
10. **科研论文定位**：如 Phase 2 梯度完全不稳定，可改为“Counterfactual Learning Opportunities for Harness Evolution”而非坚持 VALU；若 Phase 1 也无效，停止该主线。

---

## 14. 预期论文 Story 与贡献表述（仅在实验成功后使用）

**科学问题**：现有 Harness 主要优化执行时的表现，而 Harness 也决定模型能从任务交互中获得怎样的监督。可否主动设计可验证教学干预，并利用与真实奖励相关的训练信号反馈优化 Harness，使模型在没有临时帮助的部署环境中真正习得能力？

**可能的论文结构**：

1. 引言：执行支架与学习支架的目标不完全相同；相关工作已经进行协同进化但未充分刻画干预的边际学习价值。
2. 现象实验：自动代劳、局部反馈、完整答案在相同失败状态上生成不同的监督；证明某些差异转化为固定部署 Harness 下的训练后能力。
3. 方法：LOHI 原子干预 + 反事实配对重放 + Feedback-to-Supervision + VALU 局部梯度反馈 + 受限候选搜索。
4. 理论：奖励梯度估计、一阶局部改进方向、估计不确定性和训练–部署状态分布限制；不宣称完整训练全局保证。
5. 结果：AppWorld 主要实验、梯度可靠性/成本、SFT/可选 RL、多轮进化、跨模型/环境。
6. 消融：单独创新 1/2、样本量与教师预算、奖励噪声、LoRA 子空间、长期收益与遗忘。
7. 局限：候选反向计算仍有成本；奖励稀疏；训练监督可迁移性依赖环境权限和合法动作转换。

**建议贡献句（暂不写成已经证实）**：

- 提出并验证一种面向当前学生能力缺口的受控 Harness 教学干预机制，而不只是提升当前任务完成率。
- 研究与真实 Verifier 奖励对齐的局部训练效用，分析它能否作为受限 Harness 修改的反馈信号，以及其估计方差和计算成本。
- 在统一部署环境、等计算预算和多轮更新下，检验该反馈闭环是否改善模型能力的获得与保持。

---

## 15. 项目状态与结束语

**当前项目状态**：Concept / Research Design。已完成初步文献核查、问题定位、数学代理与实验计划；**尚未完成真实 AppWorld 机制实验，也没有 VALU 排序可靠性或最终模型收益的实测结果。**

当前最优先且最值得投入的任务只有两个：

1. **证明 LOHI 的不同教学干预在相同训练条件下能产生不同的、可迁移的模型能力提升。**
2. **证明 VALU 不是空洞的梯度公式，而是比简单执行/可训练率指标更稳定、更便宜、更能指导 Harness 修改的局部代理。**

如果这两点无法成立，优先诚实调整研究问题，而不是为了维持原故事继续堆模块。

> **项目核心原则**：Harness 应该不仅能“替当前模型做对任务”，也可能要“让当前模型学习下一次自己做对任务”。但是否真的做到，必须由固定部署环境下的独立训练后评测证明。

