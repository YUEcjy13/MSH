# Minimal Sufficient Help（MSH）研究文档 v0.2

> **中文暂定名**：在决定性一步上教——面向 Agent 后训练的最小充分帮助
> **英文暂定名**：*Teaching at the Decisive Step: Minimal Sufficient Help for Agent Post-Training*
> **版本**：v0.2（研究设计，**不是**已验证结论），2026-11-05
> **前置文档**：v0.1 [Learning_Aligned_Harness_Evolution_Research_Spec_v0.1.md](Learning_Aligned_Harness_Evolution_Research_Spec_v0.1.md)（保留不动）；文献依据 [reference_paper.md](reference_paper.md)；评估 [idea_assessment.md](idea_assessment.md)
> **证据标签**（沿用 v0.1）：**[论文结果]** 有出处；**[理论结论（有限条件）]** 在列明假设下推得；**[研究假设]** 未验证；**[工程建议]** 起始参数，需 Pilot 校正；**[示意]** 解释用构造。

---

## 0. 执行摘要

### 0.1 一句话

学生失败时，只在**决定性的那一步**给它**刚好够用的帮助**，帮助只作用于这一个动作，之后由学生在部署 harness 下自己走完、由环境验证。用这样拼出来的轨迹训练，并让"教学 harness"朝着"帮得更少、仍能修复"的方向进化。

### 0.2 核心原理

**最小充分帮助**：在保证修复成功的前提下，选择使"修复后的目标动作分布"离学生当前策略最近的帮助。距离用 KL 散度度量，记为**修复距离** $\kappa$（§2.4）。

这个原理有三个来源：

1. **理论**：LEAP（2410.05434）的性能界把学生训练后的表现分成两部分：教师在学生状态上的表现，减去可实现性差距。帮助越多，第一项越好，第二项越差。§2 证明，在"修复即可"的接受条件下，这个界在每个状态上的最优解就是修复距离最小的帮助。
2. **证据**：帮助过多有害，已被多篇论文观察到。LEAP 特权程度呈倒 U（73.1% / 约 91% / 5.22%）；Harness-Zero 给审查者 oracle 答案后，SFT 只有 15%；HarnessAdapt-RL 中提示档比机制档差；Yu et al. 中完整模仿专家下降 14.9 点。**[论文结果]**
3. **统一**：已有方法都对应"帮助阶梯上某个固定档位、某个固定作用位置"的特例（§4）。MSH 在每个状态上选档。

### 0.3 与 v0.1 的关系

| v0.1 组件 | v0.2 中的处理 | 原因 |
|---|---|---|
| VALU：$U=-g_R^\top g_H$ | 不再作为主信号，降为 RQ2 中被比较的代理之一 | $g_R$ 只能强化已采样到的行为，弱学生上近似为零；噪声大、成本高；公式与 NICE 相同 |
| LOHI 四种 harness | 变成按信息量排序的**帮助阶梯** $L_0$–$L_4$ | 不同干预放到同一条信息轴上比较，"机制差异"和"有没有标签"不再混在一起 |
| F2S 事后转换 | 改为**单动作拼接 + 无帮助续写**，构造出的数据本身就合法 | 回应 PSP D.4 的跨视角崩溃和提示残留 |
| GEPA 修改训练 harness | 改为进化**教学 harness**，目标是降低修复距离、保持修复覆盖率 | 保留"harness 按学习需求进化"的初衷，而且目标不需要训练就能测 |
| 固定 $H_{\rm serve}$ 评测 | 保留，作为主指标 | — |

### 0.4 研究问题

- **RQ1 现象**：在同一批决定性状态、相同监督 token 下，帮助档位与部署迁移收益 $\Delta_{\rm serve}$ 是什么关系？是"最小够用最好"、倒 U，还是"越多越好"？
- **RQ2 原理**：修复距离 $\kappa$ 能否比 trainable rate、SkillScaffold 的 $U_{\rm grp}$、HiLL 的整轨迹 $\rho$、梯度对齐 $-g_R^\top g_H$ 更好地预测哪种帮助能迁移？
- **RQ3 方法**：在同等总算力下，按状态选档的 MSH，是否优于每一个固定档位的方法（拒绝采样、PSP 式任务级提示、Yu / Harness-Zero 式教师改写、OEC 式教师续写、完整专家模仿）？
- **RQ4 闭环**：多轮之后，各失败簇的"所需帮助"是否下降？教学 harness 进化能否在不降低覆盖率的情况下进一步降低修复距离？

### 0.5 明确不做、不声称

- 不声称"模型–harness 交替"、"撤除支架后评测"、"按学生错误生成提示"、"在学生状态上纠错"本身是新的。这些都有先例（见 reference_paper.md §1）。
- 不声称 §2 的界对多步非凸训练有保证。它是有限条件下的分解，用来说明选择准则的来源。
- 训练期的帮助不得读取测试断言、评测脚本、非 API 可达的数据库内容。合法信息源见 §3.4 白名单。
- 不预设 RQ1 的答案。如果"越多越好"，方法论文不成立，转为实证论文（§6）。

---

## 1. 问题定义

### 1.1 记号

| 符号 | 含义 |
|---|---|
| $x$ | 任务，包含用户指令和初始环境状态 |
| $H_{\rm serve}$ | 固定的部署 harness，主实验全程冻结 |
| $\pi_\theta$ | 学生策略，$\theta$ 为可训练参数（LoRA） |
| $s_t$ | 第 $t$ 步时学生在 $H_{\rm serve}$ 下可见的上下文 |
| $a_t$ | 第 $t$ 步学生生成的动作（思考文本 + 代码或工具调用） |
| $\tau=(s_0,a_0,o_1,s_1,a_1,\ldots)$ | 轨迹，$o_t$ 为环境观测 |
| $R_x(\tau)\in\{0,1\}$ | 环境 verifier 给出的任务奖励 |
| $T$ | 轨迹的最大步数 |
| $Q_\theta(s,a)$ | 在 $s$ 执行 $a$ 后，学生**无帮助**续写到结束的成功概率 |
| $h_\ell$ | 第 $\ell$ 档帮助，$\ell\in\{0,1,2,3,4\}$ |
| $\mathcal I_\ell$ | 生成 $h_\ell$ 时允许读取的信息集合 |
| $k^\star$ | 一条失败轨迹的决定性步 |
| $\kappa_\ell(s)$ | 在状态 $s$ 用第 $\ell$ 档帮助时的修复距离 |
| $\mathcal G$ | 教学 harness：决定性步定位器 + 各档帮助生成器 |

### 1.2 部署目标

学生在固定部署 harness 下的期望奖励：

$$J(\theta)=\mathbb E_{x\sim\mathcal D}\,\mathbb E_{\tau\sim p_\theta(\cdot\mid x;\,H_{\rm serve})}\big[R_x(\tau)\big].$$

一轮训练的主指标是留出任务上的提升：

$$\Delta_{\rm serve}=J(\theta_{t+1})-J(\theta_t).$$

训练期 harness 下的提升只作为次要指标，并且必须单独标注，不能当作学生能力的提升。

### 1.3 帮助的统一表示

所有训练期干预统一写成**帮助**：一条只在训练期出现、插入到某一步上下文中的消息 $h_\ell$。帮助按可读信息量排序：

$$\mathcal I_0\subseteq\mathcal I_1\subseteq\mathcal I_2\subseteq\mathcal I_3\subseteq\mathcal I_4.$$

带帮助时，学生在第 $k$ 步的动作分布记为 $\pi_\theta(\cdot\mid s_k,h_\ell)$。第 $0$ 档 $h_0=\varnothing$，等于学生自己重新采样。第 $4$ 档由教师直接给出动作，此时动作分布记为 $\pi_{\rm T}(\cdot\mid s_k,\mathcal I_4)$。

### 1.4 为什么只在决定性一步帮助

已有方法的帮助作用范围不同，带来的训练–部署偏移也不同：

- **任务级帮助**（PSP、HiLL、HarnessAdapt-RL skill）：提示从第一步起就留在上下文里，轨迹中的**每个**动作都以它为条件。如果训练时保留提示，部署时它消失；如果训练时剥掉提示，每一轮都变成跨视角样本。PSP D.4 显示后者在多轮 agent 上会崩溃。**[论文结果]**
- **教师续写到结束**（OEC、完整模仿）：从切换点之后的所有动作都来自教师分布。Yu et al. 中这种做法改变了学生的规划节奏。**[论文结果]**
- **MSH**：帮助只出现在第 $k^\star$ 步的上下文中。选中动作 $a^\star$ 后，帮助消息从上下文中删除，第 $k^\star+1$ 步之后由学生在 $H_{\rm serve}$ 下无帮助续写。于是训练轨迹里只有 $a^\star$ 这一个动作是"离策略"的，其余状态都是学生在部署条件下真实可达的。

**[示意]** Venmo 任务："批准本月来自室友的请求"。学生在第 3 步写了"批准全部本月请求"，漏掉了室友条件。MSH 的处理如下：

1. 定位到第 3 步是决定性步：只替换这一步，学生就能无帮助走完并通过验证。
2. 在第 3 步依次尝试各档帮助：
   - $L_0$：重新采样 8 次，没有一次通过；
   - $L_1$：告诉学生"这一步会导致任务失败"，仍然没有通过；
   - $L_2$：告诉学生"用户指令里有两个筛选条件"，有 3 次通过。
3. 取 $L_2$ 下通过的动作 $a^\star$（先查室友列表，再筛选后批准）。上下文里**不保留** $L_2$ 的提示，后续由学生自己续写。
4. 训练轨迹 = 学生前 2 步 + $a^\star$ + 学生自己的续写。

---

## 2. 理论：为什么是"最小充分"

### 2.1 帮助目标策略

设 $\pi_\ell(\cdot\mid s)$ 为第 $\ell$ 档帮助下的动作分布：$\ell\le 3$ 时 $\pi_\ell(\cdot\mid s)=\pi_\theta(\cdot\mid s,h_\ell)$，$\ell=4$ 时 $\pi_4(\cdot\mid s)=\pi_{\rm T}(\cdot\mid s,\mathcal I_4)$。给定修复阈值 $\beta\in(0,1]$，定义**接受分布**：

$$\pi^{\rm acc}_\ell(a\mid s)=\frac{\pi_\ell(a\mid s)\,\mathbb 1\!\left[Q_\theta(s,a)\ge\beta\right]}{p^{\rm acc}_\ell(s)},\qquad p^{\rm acc}_\ell(s)=\sum_{a}\pi_\ell(a\mid s)\,\mathbb 1\!\left[Q_\theta(s,a)\ge\beta\right].$$

记决定性状态集合为 $\mathcal S_{\rm dec}$，第 $\ell$ 档能修复状态 $s$ 当且仅当 $p^{\rm acc}_\ell(s)>0$，能修复的档位集合记为 $\mathcal L_{\rm suf}(s)$。给每个决定性状态分配一个档位 $\ell(s)$，得到**帮助目标策略**：

$$\pi^\dagger(\cdot\mid s)=\begin{cases}\pi_\theta(\cdot\mid s), & s\notin\mathcal S_{\rm dec},\\[2pt] \pi^{\rm acc}_{\ell(s)}(\cdot\mid s), & s\in\mathcal S_{\rm dec}.\end{cases}$$

MSH 的训练数据正是从 $\pi^\dagger$ 采样的轨迹，学习目标是让 $\pi_\theta$ 模仿 $\pi^\dagger$。

### 2.2 性能分解 **[理论结论（有限条件）]**

**假设**：

- **A1**：训练采用跨轮聚合数据的 no-regret 模仿（DAgger / LEAP 的设定），$N$ 轮后平均 regret 为 $\gamma(N)$，且 $\gamma(N)\to 0$。
- **A2**：策略类 $\Pi$ 包含所有只依赖学生可见上下文的策略，因此 $\pi_\theta\in\Pi$（LEAP 的同一假设，忽略模型容量限制）。
- **A3**：恢复常数 $H(\pi^\dagger)=\max_{s,a}\lvert A^{\pi^\dagger}(s,a)\rvert$ 有限，$A^{\pi^\dagger}$ 为 $\pi^\dagger$ 的优势函数。
- **A4**：一轮之内，决定性状态集合与各状态的档位分配固定。

**命题 1**：在 A1–A4 下，学到的策略 $\hat\pi$ 满足

$$\frac{1}{T}J(\hat\pi)\ \ge\ \frac{1}{T}J(\pi^\dagger)\ -\ H(\pi^\dagger)\Big(\bar\rho\,\bar\epsilon_{\rm dec}+\gamma(N)\Big),\tag{1}$$

其中 $\bar\rho$ 是 $\pi^\dagger$ 轨迹中决定性步所占的期望比例，$\bar\epsilon_{\rm dec}$ 是决定性状态上的平均可实现性差距：

$$\bar\epsilon_{\rm dec}=\mathbb E_{s\sim d^{\pi^\dagger}_{\rm dec}}\Big[\min_{\pi\in\Pi}\big\lVert\pi^\dagger(\cdot\mid s)-\pi(\cdot\mid s)\big\rVert_1\Big].$$

**推导思路**：LEAP Thm B.4 给出 $\frac{1}{T}J(\hat\pi)\ge\frac{1}{T}J(\pi^E)-H(\pi^E)\big(\epsilon+\gamma(N)\big)$，其中 $\epsilon$ 是各步可实现性差距的平均。把 $\pi^E$ 取为 $\pi^\dagger$，按状态是否决定性拆开 $\epsilon$：非决定性状态上 $\pi^\dagger=\pi_\theta\in\Pi$，差距为 $0$；只剩决定性状态，于是 $\epsilon=\bar\rho\,\bar\epsilon_{\rm dec}$。

**注意**：LEAP 的 $\epsilon$ 对所有学习者诱导的状态分布取上确界，这里改为在 $d^{\pi^\dagger}$ 上取期望，属于近似，需要实验检验。

**含义**：

- 第一项 $J(\pi^\dagger)$ 由"修复了多少失败"决定，帮助越多越容易修复。
- 第二项由决定性状态上的可实现性差距决定，帮助携带的信息越多，学生越难在无帮助时复现。
- 由于帮助只作用于决定性步，$\bar\rho$ 约为 $1/T$ 量级，偏移被限制在每条轨迹一个动作上。这正是 §1.4 的设计理由。任务级帮助对应 $\bar\rho\approx 1$。

### 2.3 推论：逐状态的最小充分帮助

在接受条件 $Q_\theta(s,a)\ge\beta$ 下，一个决定性状态只要被修复，它对 $J(\pi^\dagger)$ 的贡献至少达到同一下界，**与用了哪一档无关**。因此在修复覆盖率固定时，式 (1) 的下界在每个状态上分别取到最优：

$$\ell^\star(s)=\arg\min_{\ell\in\mathcal L_{\rm suf}(s)}\ \epsilon_\ell(s),\qquad \epsilon_\ell(s)=\min_{\pi\in\Pi}\big\lVert\pi^{\rm acc}_\ell(\cdot\mid s)-\pi(\cdot\mid s)\big\rVert_1.$$

如果 $\epsilon_\ell$ 随信息量单调增加，这就是"能修复的最低档"。单调性没有保证，例如更具体的提示可能反而让动作更自然。所以实际选择时不用档位编号，而用 §2.4 的可计算上界 $\kappa$。

覆盖率与可实现性之间还有一个取舍：某个状态只有高档帮助才能修复时，修复它会提高第一项，也会提高第二项。写成拉格朗日形式：

$$\max_{\{\ell(s)\}}\ \sum_{s\in\mathcal S_{\rm dec}}\Big(\mathbb 1\!\left[\ell(s)\in\mathcal L_{\rm suf}(s)\right]g(s)-\lambda\,\epsilon_{\ell(s)}(s)\Big),$$

$g(s)$ 为修复该状态的收益。它给出一个两步规则：**每个状态先选修复距离最小的可修复档；如果这个最小距离仍超过阈值 $\kappa_{\max}$，就不修复。** 这个阈值对应 LEAP 中约束特权专家的 $\delta$。

### 2.4 修复距离：可实现性差距的可计算上界

**命题 2**：在 A2 下，对任意决定性状态 $s$ 和可修复档 $\ell$，

$$\epsilon_\ell(s)\ \le\ \big\lVert\pi^{\rm acc}_\ell(\cdot\mid s)-\pi_\theta(\cdot\mid s)\big\rVert_1\ \le\ \sqrt{2\,\kappa_\ell(s)},\qquad \kappa_\ell(s)=\mathrm{KL}\big(\pi^{\rm acc}_\ell(\cdot\mid s)\,\big\Vert\,\pi_\theta(\cdot\mid s)\big).$$

第一个不等号成立是因为 $\pi_\theta\in\Pi$，第二个是 Pinsker 不等式。$\kappa_\ell(s)$ 称为**修复距离**：学生当前策略到"修复后的目标动作分布"有多远。

**分解**：把接受分布的定义代入 KL，得到精确等式

$$\kappa_\ell(s)=\underbrace{\mathbb E_{a\sim\pi^{\rm acc}_\ell(\cdot\mid s)}\Big[\log\pi_\ell(a\mid s)-\log\pi_\theta(a\mid s)\Big]}_{\text{依赖度：帮助把学生的行为改变了多少}}\ +\ \underbrace{\log\frac{1}{p^{\rm acc}_\ell(s)}}_{\text{稀有度：在该档下修复动作有多难采到}}.\tag{2}$$

两个特例：

- **$L_0$（学生自己重新采样）**：$\pi_0=\pi_\theta$，依赖度为 $0$，$\kappa_0=\log\big(1/p^{\rm acc}_0\big)$。学生自己越难采到正确动作，距离越远。这就是拒绝采样的代价。
- **$L_4$（教师给出确定动作 $a^{\rm T}$）**：接受分布是单点，$\kappa_4=-\log\pi_\theta(a^{\rm T}\mid s)$，即学生对教师动作的惊讶度。

中间各档在"帮助改变行为"与"修复变得容易"之间取舍。最小充分帮助就是在这条取舍曲线上取 $\kappa$ 最小的点。

**估计量**：在状态 $s$、第 $\ell$ 档采样 $m$ 个动作，每个动作做 $n$ 次无帮助续写来估计 $Q_\theta$，记通过阈值的动作集合为 $\mathcal A_\ell$：

$$\hat\kappa_\ell(s)=\frac{1}{\lvert\mathcal A_\ell\rvert}\sum_{a\in\mathcal A_\ell}\Big[\log\pi_\ell(a\mid s)-\log\pi_\theta(a\mid s)\Big]+\log\frac{m}{\lvert\mathcal A_\ell\rvert}.$$

$\ell\le 3$ 时两项对数概率都来自学生自己（一个带帮助、一个不带），需要开放权重和两次前向计算，不需要反向传播。$\ell=4$ 时只需要 $\log\pi_\theta(a^{\rm T}\mid s)$。

**与已有信号的关系**：

| 信号 | 作用位置 | 是否含稀有度项 | 参照 |
|---|---|---|---|
| HiLL 的 $\rho=\log\pi(\tau\mid q+h)-\log\pi(\tau\mid q)$ | 整条轨迹 | 否 | 同一轨迹 |
| PSP 的 $d_t=\log\pi(a_t\mid s_t,\sigma)-\log\pi(a_t\mid s_t)$ | 单轮（只用于分析） | 否 | 同一轮 |
| SkillScaffold 的 $U_{\rm grp}$ | 整条轨迹，按成败加权 | 否 | 同一题的 Scout |
| MSH 的 $\kappa_\ell(s)$ | 决定性状态的单个动作 | **是** | 学生当前策略在同一状态的分布 |

$\kappa$ 的不同之处在于：它是在**同一状态**上、对**经环境验证可修复**的动作分布算的 KL，稀有度项让"学生自己重新采样"与"给提示"可以放在同一把尺子上比较。

### 2.5 理论的局限

- A2 忽略了模型容量，真实的 $\epsilon$ 会更大。A1 要求跨轮聚合数据，实验中应采用聚合（§3.6）。
- 命题 1 的界很松，只用来给出**排序准则**，不用来预测数值。
- $Q_\theta$ 用 $n$ 次续写估计，接受判定有噪声；$\hat\kappa$ 在 $m$ 较小时方差大，需要报告置信区间。
- 序列级对数概率对长代码动作数值很大。同一状态的不同档位之间可以比较，跨状态比较时需要按 token 数归一化。
- "单一决定性步"是假设，需要在 Phase 1 实测比例。PSP 统计 78% 的成功特权轨迹只有 1 个决定性轮次、没有超过 3 个的，但那是任务级提示下的统计。**[论文结果]**

---

## 3. 方法

### 3.1 总流程

```text
第 t 轮：学生 θ_t，部署 harness H_serve 固定，教学 harness G_t

① 部署态采样      θ_t 在 H_serve 下跑训练任务 → 成功轨迹 / 失败轨迹
② 定位决定性步    失败轨迹 → 定位器给候选步 → 环境重置 + 重放前缀 → 替换该步 → 学生无帮助续写
                  → 能通过验证的最早一步记为 k*
③ 帮助阶梯搜索    在 s_k* 上依次尝试 L0 → L4，每档采样 m 个动作，各做 n 次无帮助续写
                  → 得到可修复档位及其修复距离 κ̂，选 κ̂ 最小者；超过 κ_max 则放弃
④ 拼接构造数据    学生前缀 + a*（上下文不含帮助）+ 学生无帮助续写，构造出的数据本身就合法
⑤ 训练            聚合各轮数据，固定 token 预算做 LoRA-SFT → θ_{t+1}
⑥ 教学 harness 进化  在留出的决定性状态上优化 G：覆盖率不降、平均 κ 更低（不需要训练）
⑦ 评测与课程      θ_{t+1} 在 H_serve 留出集上评测；按失败簇统计"所需帮助"，决定下一轮预算
```

### 3.2 步骤 ①：部署态采样

- 学生在 $H_{\rm serve}$ 下对训练任务各采 $r$ 条轨迹（**[工程建议]** $r=4$），记录完整上下文、动作 token、环境观测、代码执行结果和 verifier 结果。
- 成功轨迹直接进入数据池，相当于 $L_0$ 档的自然成功。失败轨迹进入步骤 ②。
- 每条轨迹存下"前缀可重放"所需的全部信息：任务 ID、环境版本、每步执行的代码。重放的方式是重置起始状态，再按顺序执行已记录的代码，不依赖中途快照（AppWorld 论文只保证起始状态可重置）。

### 3.3 步骤 ②：反事实定位决定性步

对失败轨迹 $\tau$，定义决定性步为"只替换这一步、之后学生无帮助就能修复"的最早一步：

$$k^\star(\tau)=\min\Big\{k:\ \hat Q_\theta\big(s_k,a^{\rm T}_k\big)\ge\beta\Big\},$$

其中 $a^{\rm T}_k$ 是教师在第 $k$ 步给出的替换动作（第 $4$ 档）。

- **候选步排序**：定位器（教师 LLM，读失败轨迹和公开信息）给出最可疑的 $K$ 个步（**[工程建议]** $K=3$），从早到晚验证。
- **验证**：重放前缀到第 $k$ 步，执行 $a^{\rm T}_k$，学生无帮助续写 $n$ 次，按通过比例估计 $\hat Q_\theta$。
- **判定**：用环境验证，不用 LLM judge 判断"哪步错了"。Yu et al. 用 LLM 定位失败 turn，这里改成了反事实验证。
- **多步失败**：如果 $K$ 个候选都无法单步修复，就标记为"多步失败"。v0.2 先不处理，只统计比例；如果比例很高，再扩展为逐步迭代定位（修好第一步、续写、再定位下一步）。

### 3.4 步骤 ③：帮助阶梯

**各档定义与信息白名单**：

| 档位 | 帮助内容 | 生成者可读的信息 $\mathcal I_\ell$ |
|---|---|---|
| $L_0$ 重新采样 | 无 | 无 |
| $L_1$ 结果信号 | "这一步会导致任务失败，请重新考虑" | 只有步骤 ② 的反事实结论这一个二值事实 |
| $L_2$ 约束提示 | 指出用户指令中被违反或遗漏的约束类别，不给做法 | 用户指令、学生轨迹、公开 API 文档 |
| $L_3$ 机制提示 | 指出应采用的做法（需要哪类 API、哪个步骤），不给代码和具体值 | 上一档的信息 + 训练集参考解 |
| $L_4$ 教师动作 | 教师直接写出这一步的动作 | 同 $L_3$ |

**所有档位一律禁止读取**：测试断言及其自然语言描述、评测脚本、无法通过 API 获得的数据库内容、任何测试集信息。$L_3$ 的输出还要过泄漏过滤：不得包含当前上下文中没有出现过的具体值，例如 ID、金额、人名。

**搜索规则**：

1. 从 $L_0$ 开始逐档上升。每档采样 $m$ 个动作（**[工程建议]** $m=4$），每个动作做 $n$ 次无帮助续写（**[工程建议]** $n=4$，$\beta=0.5$，即至少 2 次通过），按 §2.4 计算 $\hat\kappa_\ell$。
2. 找到第一个可修复档 $\ell_{\min}$ 后，预算允许时再试 $\ell_{\min}+1$ 档，用来检查单调性。
3. 在已试过的可修复档中，选 $\hat\kappa$ 最小的档和对应动作 $a^\star$。动作选择：在该档的通过集合 $\mathcal A_\ell$ 中取 $\log\pi_\theta(a\mid s)$ 最大者，即学生最容易产生的那个修复。
4. 若最小 $\hat\kappa>\kappa_{\max}$，放弃该状态，计入"不可实现"统计。

### 3.5 步骤 ④：拼接构造数据

训练轨迹由三段组成：

$$\tilde\tau=\big(\underbrace{s_0,a_0,\ldots,s_{k^\star-1},a_{k^\star-1}}_{\text{学生前缀}},\ \underbrace{s_{k^\star},a^\star}_{\text{修复动作}},\ \underbrace{o_{k^\star+1},s'_{k^\star+1},a'_{k^\star+1},\ldots}_{\text{学生无帮助续写}}\big),\qquad R_x(\tilde\tau)=1.$$

- 帮助消息 $h_\ell$ 只在生成 $a^\star$ 时出现在上下文里，写入 $\tilde\tau$ 时被删除。后续上下文由真实环境在 $H_{\rm serve}$ 下产生。所以 $\tilde\tau$ 的每个状态都是部署条件下真实可达的，不需要事后转换。
- **提示残留**：$a^\star$ 的思考文本可能引用帮助，例如"根据提示，需要检查室友"。处理方式是先用规则加 LLM 检测引用；检测到引用时，只监督这一步的代码部分，思考文本不计 loss。这一点在 §5.3 做消融。
- **身份泄漏**：同一失败状态在不同档位下得到的数据，只进入各自实验臂，不放进同一训练批（Multi-Harness RL 发现优势会编码 harness 身份）。

**训练损失**：

$$\mathcal L(\theta)=-\sum_{\tilde\tau\in\mathcal D}\Big[\sum_{t\ne k^\star}\log\pi_\theta(a_t\mid s_t)\ +\ w(a^\star)\,\log\pi_\theta(a^\star\mid s_{k^\star})\Big],\qquad w(a^\star)=\exp\!\Big(-\frac{\max(\bar\kappa,0)}{T_w}\Big),\tag{3}$$

其中 $\bar\kappa$ 是按 token 数归一化后的修复距离，$T_w$ 是温度。不加权（$w\equiv 1$）作为消融。前缀和续写里的学生动作照常监督。PSP 的梯度分析显示，迁移主要来自这些非决定性轮次。**[论文结果]**

### 3.6 步骤 ⑤：训练

- **v0.2 主线用 SFT**（LoRA），理由有三：成本低、工业界常用、和"教师预算分配"这类问题的已有工作可比（OEC、Few Teacher Steps、Harness-Zero、Yu）。RL 版本放到 Phase 6。
- 数据混合：拼接轨迹，加上学生自己的自然成功轨迹（**[工程建议]** 按 Yu et al. 约 8:1 起步，Pilot 校正）。
- 按 A1，**跨轮聚合**数据，旧数据保留。各实验臂的监督 token 数、优化步数、学习率保持一致。

### 3.7 步骤 ⑥：教学 harness 进化

教学 harness $\mathcal G$ 包括决定性步定位器和 $L_1$–$L_3$ 的帮助生成器（prompt 模板、读取哪些信息、输出格式）。目标是在留出的决定性状态集合 $\mathcal S_{\rm val}$ 上**帮得更少、仍能修复**：

$$\max_{\mathcal G}\ \mathrm{Cov}(\mathcal G)-\lambda\,\bar\kappa(\mathcal G)\qquad \text{s.t.}\qquad \mathrm{Leak}(\mathcal G)=0,$$

$$\mathrm{Cov}(\mathcal G)=\frac{1}{\lvert\mathcal S_{\rm val}\rvert}\sum_{s\in\mathcal S_{\rm val}}\mathbb 1\!\left[\min_\ell\hat\kappa_\ell(s;\mathcal G)\le\kappa_{\max}\right],\qquad \bar\kappa(\mathcal G)=\mathbb E_{s\ \text{被覆盖}}\Big[\min_\ell\hat\kappa_\ell(s;\mathcal G)\Big].$$

- 这个目标**不需要训练模型**，只需要采样、续写和前向计算，比"每个候选训一遍"便宜得多。
- 候选编辑由反思式提议器生成（可借用 GEPA 的反思数据格式），在 $\mathcal S_{\rm val}$ 上做配对 bootstrap，只有提升的置信区间不含 $0$ 才接受。不直接沿用 GEPA 的 minibatch 接受规则（原因见 idea_assessment.md M5）。
- **校准**：每隔若干轮，取 $\bar\kappa$ 差异最大的两个教学 harness 各训一次，检查"$\bar\kappa$ 更低"是否真的对应"$\Delta_{\rm serve}$ 更高"。这是对 RQ2 的在线检验。
- $\mathrm{Leak}$ 审计：关键词与具体值检测（π-Distill 的做法），加上帮助文本与测试断言描述的相似度检查。

### 3.8 步骤 ⑦：多轮与课程

- 每个失败簇 $c$ 在第 $t$ 轮的"所需帮助"记为 $\bar\kappa_c^{(t)}$，同时记录档位分布。学习进度用 ALP 式的 $\big\lvert\bar\kappa_c^{(t)}-\bar\kappa_c^{(t-1)}\big\rvert$ 估计，用来在簇之间分配下一轮的采样预算。
- 一个簇的大部分决定性状态只需 $L_0$ 就能修复时，说明学生已经自己会了，这个簇退役。
- 每轮学生变强，决定性状态会移到新的位置，教学 harness 随之调整。这就是"模型–教学 harness 协同进化"的具体形式。

### 3.9 自教变体

$L_2$–$L_4$ 的帮助由学生自己生成：学生读训练集参考解（特权信息），为自己写提示或动作。这对应 LEAP 的自我改进设定，在 ALFWorld 上 65.7 → 91.8，与 gpt-4o 教师持平。**[论文结果]** 它去掉了对强教师的依赖，是论文中"递归自我改进"故事的落脚点。

### 3.10 伪代码

```python
# 研究逻辑伪代码，不是可直接运行的库调用
for t in range(num_rounds):
    succ, fail = rollout(theta, H_serve, train_tasks, r=4)          # ①
    data = list(succ)                                              # L0 自然成功
    for tau in fail:
        k = locate_decisive_step(tau, G.locator, teacher, beta)    # ② 反事实验证
        if k is None:
            log("multi_step_failure", tau); continue
        s = replay_prefix(tau, k)                                  # 重置 + 重放前缀
        best = None
        for level in ladder_levels(G, max_extra=1):                # ③ L0 → L4
            acts = sample_actions(theta, s, help=G.make_help(level, s))
            ok = [a for a in acts if Q_hat(theta, s, a, n=4) >= beta]  # 无帮助续写
            if ok:
                kappa = kappa_hat(theta, s, level, ok, m=len(acts))
                if best is None or kappa < best.kappa:
                    best = Pick(level, argmax_logp(theta, s, ok), kappa)
        if best is None or best.kappa > kappa_max:
            log("unrealizable", tau); continue
        data.append(splice(tau, k, best.action, continue_unaided(theta, s, best.action)))  # ④
    D_all = aggregate(D_all, data)
    theta = sft(theta, D_all, token_budget, weights=w_kappa)       # ⑤
    G = evolve_teaching_harness(G, S_val, objective="Cov - lambda*kappa")  # ⑥
    report(eval(theta, H_serve, heldout_tasks), help_curves(data))         # ⑦
```

---

## 4. 已有方法作为 MSH 的特例

MSH 有两个自由度：帮助**作用在哪里**，**给多少**。已有方法都把这两者固定在某个取值上：

| 方法 | 作用位置 | 帮助档位 | 是否按状态选择 | 训练数据中帮助是否保留 |
|---|---|---|---|---|
| 拒绝采样 SFT / GRPO | 整条任务 | 只有 $L_0$ | 否 | — |
| PSP、HiLL、HarnessAdapt-RL skill | 任务开头，整条轨迹生效 | 相当于 $L_2$–$L_3$ | PSP 按组成功率门控；HiLL 按迁移奖励选提示 | 保留 |
| Scaf-GRPO、SAGE | 任务开头 | 逐级上升到够用 | 按"能否成功"选，任务级 | 保留 |
| Yu et al.、Harness-Zero、UOPD | 单个出错步 | 只有 $L_4$ | UOPD 按教师不确定度选步 | — |
| OEC、OP-SHORT | 切换点之后全部 | $L_4$，教师续写 | 否 | — |
| 完整专家模仿 | 全部 | $L_4$ 的极端 | 否 | — |
| LEAP | 每一步都可改写 | 手工设定的全局特权程度 | 否 | 不保留，但动作不经环境验证 |
| **MSH** | **决定性步，一个动作** | **$L_0$–$L_4$ 按 $\kappa$ 选** | **是，逐状态** | **不保留，续写经环境验证** |

这张表就是实验设计的骨架：RQ1 固定作用位置、扫档位；RQ3 让 MSH 与每一行比较。

---

## 5. 实验设计

### 5.1 环境、模型与划分

| 项 | 选择 | 说明 |
|---|---|---|
| 主环境 | AppWorld（锁定仓库 SHA） | 起始状态可重置，按数据库状态 diff 评测，前缀可确定性重放。论文划分为 Train 105 / Dev 60 / Test-N 168 / Test-C 417，每个场景 3 个任务。实际数量以仓库为准，PSP 用的是 90 / 57 |
| $H_{\rm serve}$ | 仓库中的 ReAct 类代码 agent，全程冻结 | 版本与提示模板写入 manifest |
| 学生 | Qwen3-4B-Instruct-2507，**先做 SFT warm-start**；备选 Qwen3-8B | 未训练时 AppWorld test-normal TGC 约 5.4（PSP Table 1），几乎没有可修复的失败。warm-start 目标是 base TGC 达到 15–30%（**[工程建议]**）。warm-start 数据与后续实验隔离 |
| 教师 | 公司可用的强 API 模型 | 用于定位器和 $L_2$–$L_4$。自教变体中由学生自己担任 |
| 第二环境（Phase 6） | τ²-bench（锁定版本） | 检验跨环境泛化 |

**数据划分（按场景切分，防止同一场景的三个任务跨集合泄漏）**：

- Train：步骤 ①–④ 的数据生成。
- Dev 的一半：教学 harness 进化用的 $\mathcal S_{\rm val}$。
- Dev 的另一半：checkpoint 选择和超参选择。
- Test-N 与 Test-C：只在锁定方法之后用于最终报告。

### 5.2 指标

| 指标 | 定义 | 用途 |
|---|---|---|
| $\Delta_{\rm serve}$（TGC / SGC） | 新旧模型在 $H_{\rm serve}$ 下留出任务上的差，用 AppWorld 官方统计接口 | **主指标** |
| 单步可修复率 | 失败轨迹中能被单步修复的比例 | 检验"单一决定性步"假设 |
| 档位分布 $\ell^\star$ | 各档成为最小充分档的比例，按失败簇拆开 | 描述性结果 |
| 修复距离 $\hat\kappa$ | §2.4 估计量，报告依赖度与稀有度两项 | 方法核心量 |
| 覆盖率 Cov | 可修复且 $\hat\kappa\le\kappa_{\max}$ 的决定性状态比例 | 教学 harness 目标 |
| 修复产出率 | 每单位算力得到的合格拼接轨迹数 | 成本 |
| 行为恢复率 | 训练后在 $H_{\rm serve}$ 下，原先决定性状态上做对的比例 | 机制层面的内化证据 |
| 泄漏率 | 帮助文本命中禁读信息的比例；训练后模型输出中出现"根据提示"类表述的比例 | 合法性审计 |

### 5.3 对照与消融

**固定档位对照（RQ1，同一批决定性状态、同监督 token）**：

- MSH-$L_0$ / $L_1$ / $L_2$ / $L_3$ / $L_4$：同一流程，只是档位固定。
- MSH（按 $\hat\kappa$ 选档）。
- MSH-最低可修复档：按档位编号选，不按 $\hat\kappa$ 选，用来检验 $\kappa$ 是否比档位编号更好。

**外部方法（RQ3，同等总算力）**：

- 拒绝采样 SFT（只用学生自然成功）；
- PSP-SFT：任务级分析器指令，带指令成功轨迹做拒绝采样，**保留指令**做 SFT；
- Yu et al. / Harness-Zero 式：教师重写出错步，SFT；
- OEC / OP-SHORT：学生前缀 + 教师续写，扫续写长度；
- 完整专家模仿（已知有害，作为负对照）；
- LEAP：特权教师改写，动作不经环境验证。

**代理对比（RQ2）**：用以下信号代替 $\hat\kappa$ 选档，其余流程不变：trainable rate、$u(p)=1-p^G-(1-p)^G$、HiLL $\rho$、SkillScaffold $U_{\rm grp}$、梯度对齐 $-g_R^\top g_H$、随机选择。

**消融**：

- 去掉稀有度项（只用依赖度）；
- 去掉依赖度项（只用稀有度）；
- 损失不加权（$w\equiv 1$）；
- 帮助保留在上下文中（任务级化）；
- 帮助保留但续写仍无帮助；
- 决定性步改用 LLM judge 定位（不做反事实验证）；
- 只监督 $a^\star$（不监督前缀和续写）；
- 思考文本始终 mask 或始终保留；
- 不跨轮聚合。

### 5.4 预算记账

MSH 的主要开销是反事实验证和阶梯搜索中的续写，而不是教师 token。只按教师 token 比较会偏向 MSH，所以按四条轴分别记账：

$$C_{\rm total}=C_{\rm env}+C_{\rm teacher}+C_{\rm score}+C_{\rm train}.$$

- $C_{\rm env}$：学生生成 token 数与环境步数，包括采样、定位验证、阶梯续写。
- $C_{\rm teacher}$：教师调用次数与 token，分两项：生成的全部 token（含被拒绝的），以及进入训练的 token（Few Teacher Steps 的 $C_i$ 与 $C_{tr}$）。
- $C_{\rm score}$：计算 $\hat\kappa$ 的前向次数与 GPU 秒。
- $C_{\rm train}$：SFT 的优化步数与 GPU 秒。

单状态阶梯搜索的续写次数上界约为 $\sum_{\ell\le\ell_{\min}+1} m\cdot n$。**[工程建议]** 取 $m=n=4$ 时，每个状态最多 $5\times 16=80$ 次续写（5 个档位全试），再加上定位验证的 $K\cdot n=12$ 次。所有外部方法在 $C_{\rm env}+C_{\rm teacher}$ 上与 MSH 对齐。拒绝采样基线把同样的环境预算用于更多次重新采样。

### 5.5 统计

- 每个实验臂至少 **3 个训练种子**。同一 checkpoint 多次评测不能当作训练种子。
- 置信区间按场景做配对 bootstrap。Test-N 加 Test-C 共 585 个任务，Test-N 每个场景约占 1.79pp。
- Phase 1 先用 2 个实验臂 × 3 个种子估计噪声，再计算 80% 功效下的最小可检测效应，决定后续样本量。
- checkpoint 只在 Dev 上选，不在测试集上选。
- 报告档位分布和 $\hat\kappa$ 时附置信区间，并给出依赖度与稀有度两项各自的贡献。

### 5.6 分阶段计划与 Go/No-Go

| 阶段 | 目标 | 主要产出 | Go/No-Go |
|---|---|---|---|
| **P0 链路（CPU 可做）** | 搭通 AppWorld、轨迹记录、前缀重放、反事实续写、帮助阶梯、拼接、泄漏审计。学生暂用 API 模型或 CPU 上的小模型（如 Qwen3-0.6B/1.7B）跑通流程，$\hat\kappa$ 的对数概率计算用小模型调试 | 重放确定性测试、拼接合法性测试、`trajectory_schema.json`、环境 manifest | 前缀重放 100% 一致，拼接轨迹能通过 verifier 复验 |
| **P1 描述研究（需 GPU 推理，不训练）** | warm-start 后的学生上，统计单步可修复率、档位分布、$\hat\kappa$ 随档位的形状、泄漏率 | 描述性图表 | 单步可修复率 $\ge 30\%$（**[工程建议]**），否则先扩展多步定位；各档 $\hat\kappa$ 必须有可区分的差异 |
| **P2 RQ1 固定档位训练** | 同一批决定性状态、同 token，训练 $L_0$–$L_4$ 各臂与 MSH | 档位–$\Delta_{\rm serve}$ 曲线 | MSH 不差于最好的固定档，并且优于 $L_4$。若 $L_4$ 在所有失败簇上都最好，方法论文不成立，转为实证论文（§6） |
| **P3 RQ2 代理验证** | 用不同代理选档，比较 $\Delta_{\rm serve}$ 与选择 regret | 代理对比表 | $\hat\kappa$ 优于 trainable rate 与随机；若不优于 $\rho$ 或 $U_{\rm grp}$，改用更便宜的信号，方法主线不变 |
| **P4 RQ3 外部对比** | 同等总算力下与 §5.3 的外部方法比较 | 主结果表 | 优于 PSP-SFT 与教师改写，置信区间不含 0 |
| **P5 RQ4 多轮与进化** | 至少 3 轮；教学 harness 进化；自教变体 | 帮助需求曲线、多轮 $\Delta_{\rm serve}$ | 帮助需求逐轮下降；进化后的 $\bar\kappa$ 下降且对应更高 $\Delta_{\rm serve}$ |
| **P6 泛化** | τ²-bench、Qwen3-8B、RL 版本（决定性状态局部注入帮助） | 泛化表 | — |

---

## 6. 风险与退路

| 风险 | 表现 | 预防与检验 | 退路 |
|---|---|---|---|
| R1 "越多越好" | P2 中 $L_4$ 在所有簇上都最好 | P2 就是这个检验 | 转为实证论文"帮助阶梯研究：agent 后训练中该帮多少"。档位–迁移曲线、按簇的差异、$\kappa$ 的解释力本身仍是新结果 |
| R2 多步失败占多数 | 单步可修复率低 | P1 统计 | 扩展为逐步迭代定位，每条轨迹最多修 2–3 步，$\bar\rho$ 相应变大 |
| R3 学生太弱 | 大多数状态只有 $L_4$ 能修 | warm-start；P1 检查档位分布 | 换 8B，或只研究中等难度的失败簇，并如实报告完整分布 |
| R4 $\hat\kappa$ 噪声大 | 同一状态重复估计排序不稳 | 报告重复估计的一致率；增大 $m$ | 只在簇级别用 $\bar\kappa$，不在单状态上做选择 |
| R5 提示残留 | 训练后模型输出"根据提示"类表述，或凭空断言 | 泄漏率指标；思考文本 mask 消融 | 只监督决定性步的代码部分 |
| R6 帮助泄漏 verifier 信息 | 帮助复述测试断言 | 白名单 + 相似度审计 | 删除受污染的数据并重跑 |
| R7 成本过高 | 续写开销压过收益 | 四轴记账，同算力对比 | 降低 $n$；用 $L_0$ 的自然成功率预筛，跳过 $L_0$ 极易修复的状态 |
| R8 被并发工作覆盖 | Salesforce（Yu、CoTrace 同组）等发表类似工作 | 尽快完成 P1–P2 | 强调 $\kappa$ 的形式化、反事实定位与固定档位对照这几个具体机制 |

## 7. 预期贡献（实验成功后才可使用的表述）

1. **原理**：提出"最小充分帮助"，并在有限条件下证明它是学生训练后性能下界的逐状态最优解；给出可实现性差距的可计算上界——修复距离 $\kappa$，它分解为依赖度与稀有度两项。
2. **机制**：用环境反事实验证定位决定性步；在该步上沿帮助阶梯搜索，用拼接构造部署合法的训练数据，不需要事后转换。
3. **实证**：在同一批决定性状态、同监督预算下，给出帮助档位与部署迁移之间的关系（据 2026-11 的检索未见先例，投稿前需复核）；证明按状态选档优于各固定档位方法。
4. **闭环**：教学 harness 以"帮得更少、仍能修复"为目标进化，不需要训练即可评估；各失败簇的所需帮助随轮次下降，自教变体去掉了对强教师的依赖。

## 8. 待决问题（需要讨论，不自行决定）

1. **学生起点**：Qwen3-4B 先 warm-start，还是直接用 Qwen3-8B？warm-start 数据从哪里来（教师轨迹、Harness-Zero 式审查数据）？
2. **$L_3$ 能否读参考解**：AppWorld 训练集参考解属于训练期特权信息。允许读取会提高覆盖率，也会提高泄漏风险，需要明确边界。
3. **思考文本**：决定性步默认只在检测到提示引用时 mask，还是一律只监督代码？
4. **RL 的位置**：RL 版本是放在 Phase 6 作扩展，还是与 SFT 并列为主结果？
5. **论文定位**：方法论文为主、实证为退路，还是一开始就按"原理 + 实证"写？
6. **第二环境**：τ²-bench 还是 SWE 类环境？后者与 OEC、HarnessAdapt-RL 可比，但成本高。

---

## 9. 主要参考文献

PDF 在 `rsi/paper/`，逐篇笔记在 `document/reading_notes/`。

| 角色 | 文献 |
|---|---|
| 理论基础 | LEAP（2410.05434）Thm B.4 / B.6、Eq. 15–16；DAgger（1011.0686） |
| 帮助过多有害的证据 | LEAP 特权程度倒 U；Harness-Zero（2609.24974）Table 3；HarnessAdapt-RL（2610.28069）Skill-Hint 对比 Skill-Mechanism；Yu et al.（2609.09134）完整模仿 |
| 任务级帮助与跨视角问题 | PSP（2609.29051）D.4、Fig. 7；HiLL（2604.00698）；Scaf-GRPO（2510.19807）F.5；SAGE（2602.03143） |
| 学生状态纠错与预算 | OEC（2512.14895）；Few Teacher Steps（2607.04574）；UOPD（2609.34036） |
| 学习信号与代理 | SkillScaffold（2610.18807）；NICE（ICML 2025）；GradAlign（2602.21492）；HarnessBandit（2609.13739） |
| 撤除支架与评测协议 | HAT（2610.01235）；CoTrace（2610.10426）；Multi-Harness RL（2609.04518） |
| 课程与教学 | ALP-GMM（1910.07224）；L2T（1805.03643）；PAIRED（2012.02096） |
| 环境与搜索 | AppWorld（2407.18901）；GEPA（2507.19457） |
