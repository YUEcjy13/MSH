# raw_training_recipes —— "把修复动作内化进权重"的训练配方调研

调研日期：2026-12-20。方法：arXiv API 检索 + arXiv HTML 全文抓取（WebSearch/WebFetch 工具在本机不可用，改用 curl 走代理 `~/cjy/envs/proxy_env.sh`）。
标注约定：**【实测】** = 论文里跑出来的数字/设置；**【推断】** = 我基于这些数字对你们 5 条硬约束的推理，不是论文结论。

---

## 0. 结论速览（逐条对应你们的 5 条硬约束）

| 硬约束 | 文献给出的直接解释 | 最有用的替代做法 |
|---|---|---|
| ① $a^\star$ 长（40–553 token） | 长序列的 CE 损失被"最陌生的 token"主导，而这些 token 大多是**教师的措辞而不是决策**（WebKD 2610.19834）【实测】 | 不要让教师写整段动作；让教师在**学生自己的风格**里写（in-context 风格范例），或干脆不写动作只做 token 级蒸馏 |
| ② $\ell=-\log\pi_{\theta_0}(a^\star)$ 中位 142 nats | WebKD 把这个量叫 **perplexity premium**：学生自己文本 1.13 nats/token，教师原始改写 1.90，风格化改写 1.25【实测】。你们 142/240 ≈ 0.59 nats/token，比 WebKD 的教师改写**低**得多 —— 说明你们的 $a^\star$ 其实"没那么外来"【推断】 | 真正的问题不是 $a^\star$ 太外来，而是**uniform SFT 把梯度全砸在少数分叉 token 上**（见 ③） |
| ③ teacher forcing argmax 命中 86%，32/33 在第 0 个 token 分叉 | ReActOPSD 2612.07712 的 "reasoning-induced action lock-in"：错误推理既锁死学生的动作，也锁死教师的纠正（固定错误前缀时 GRPO+OPSD 只 +1pp）【实测】。这与"分叉发生在第 0 个 token"同构 | 在失败前缀和 $a^\star$ 之间**插入一个显式重审 token**（`<RETHINK>`），让分叉发生在标记处而不是内容处；强制触发时正确动作率 8.17%→78.85%【实测】 |
| ④ NLL 17/17 下降但成功率变差 | 三篇独立工作都观察到"模仿教师写的纠正动作 → 低于未训练模型"：HINT 的 SD(demo)（τ-bench Retail 27.2→22.5，WebShop 21.8→17.4）【实测】；CoT-Proxy 保留教师可见文本后 action-only 掉到 5.0%，低于初始 7.3%【实测】；IRPO 2404.14367 理论上把 max-likelihood 归为 mode-covering，慢且会被"覆盖所有高奖励模式"拖累【实测+理论】 | 换 loss 形式：前向 KL 到"gold-conditioned 自己"（GCD）、反向 KL 到"带反馈的自己"（HinT-SD/HINT）、或对已正确 token 降权（JudgeMix） |
| ⑤ rehearsal 多 1 epoch 本身 +5.9pp | 说明 17 条修复样本的梯度在 0.87% 预算下基本是噪声/漂移 | 用**域外** replay 做 KL 锚（CoT-Proxy：域外 replay +2~5pp，**域内** replay 直接把 action-only 打回初始 7.3%【实测】） |

---

## 1. 直接解释"学会了动作但任务没提升"的实证工作

### 1.1 HINT（2606.11559，Multi-Turn Agent Self-Distillation with Compressed Hindsight）
Qwen3-4B-Instruct-2507，1 epoch，16 prompts/batch，generalized JSD α=0.5 over top-100 tokens，clipped IS（ε_min=0.4, ε_max=10），lr 2e-7；teacher = policy 的 EMA（更新率 0.001）。

**【实测】4B 主结果（SR%，τ-bench Retail / Airline / WebShop）：**

| 方法 | Retail | Airline | WebShop |
|---|---|---|---|
| Base（未训练） | 27.2 | 12.0 | 21.8 |
| SD(demo)：教师每轮看完整成功示范 | **22.5** | **8.5** | **17.4** |
| SD(environment)：教师只看环境反馈 | 30.4 | 12.5 | 37.5 |
| **SFT(hint)：直接模仿纠正后的动作 $\hat a_t$** | 29.1 | 15.0 | 46.7 |
| RL(hint)：把 divergence 压成每轮一个奖励 | 31.4 | 17.5 | 60.1 |
| GRPO（G=8） | 33.2 | 17.8 | 65.0 |
| **Hint：诊断 → 教师逐 token 打分** | **34.9** | **19.6** | **68.8** |

关键句（作者原话，§4.2/§5）："SD(demo) is the only design that falls below Base, on every benchmark and at both scales… **Dense self-distillation is therefore not harmful in itself. The harm comes from a context with later actions to copy.**"
以及"SFT(hint) imitates the corrected action, so each wrong reflection becomes a target, and **about a third are incorrect or vacuous**"（§5.3）。

**【实测】token 级定位**：在 wrong-tool 轮上，SD(environment) 教师把 divergence 的 2.2% 放在 tool name、39.8% 放参数、58.0% 放推理；Hint 教师是 37.6% / 9.1% / 53.3%。→ **监督打在哪一段，比监督多少更重要。**

**对你们的意义【推断】**：你们的 L4（教师写整段动作）+ SFT 就是 SFT(hint) 这一档；它在 4B 上只比 Base 高 1.9pp（Retail），远低于 token 级蒸馏的 +7.7pp。这与你们"成功率没涨"完全一致。

### 1.2 WebKD（2610.19834，Teaching Agents in their Own Style: Blackbox Teacher Distillation for Web Agents）
这是**最对口**的一篇：教师定位学生失败轨迹里最早的错误步，从该步起重写"推理/计划/记忆/动作"五段式响应，**不执行**；Qwen-3.5 4B/9B + Gemma-4 E4B，BrowserGym/AgentLab，TimeWarp + OnlineMind2Web。

**【实测】per-token log-perplexity（学生视角）**：学生自己的文本 ≈1.13；教师原始改写 ≈1.90；WebKD 语料（教师用学生风格范例改写）≈1.25。premium **几乎全部落在 rationale token 上，而不是动作 token 上**（Fig. 2）。
**【实测】Gemma-4 E4B 在 TimeWarp v6 的成功率**：

| 变体 | v6 SR% |
|---|---|
| Zero-shot | 2.6 |
| Behavior Cloning（teacher rollouts） | 19.4 |
| BC(TW)（域内 BC） | 29.4 |
| m-GRPO | 20.7 |
| Self/Student Edit（学生自己改自己） | 23.0 |
| Off-policy Takeover（教师从失败点接管，OEC 式） | 34.3 |
| **Student Re-style Edit（教师先改，再让学生用自己的风格重写一遍，学生 on-policy 训练）** | **28.2** |
| **WebKD（教师在学生风格里改 + 动作信息量加权 + 角色非对称 KL 锚）** | **39.8** |

**【实测】方法细节**：
- P3 定位：教师读整条失败轨迹，返回最早错误步索引。
- P4 改写：每步一次独立教师调用，prompt 里带 **K=3 个学生自己写的风格范例**（从"已解出"轨迹里挖，每个源任务最多 1 条，被改的任务排除）；教师看到的是学生实际看到的观测。
- 目标（式 5）：$\mathcal{L}=\frac{\sum w_i \mathrm{CE}_i}{\sum w_i}+\beta\frac{\sum \gamma_i \mathrm{kl}_i}{\sum\gamma_i}$，其中 $\mathrm{kl}_i=e^{d_i}-d_i-1$，$d_i=\log\pi_{\text{ref}}-\log\pi_\theta(y_i^\star)$。
  - **动作信息量加权**：对每个非动作片段 $s$（一句话/从句），算 leave-one-out 贡献 $\Delta_s=\log P(a^\star|h,y^\star_{<a})-\log P(a^\star|h,y^\star_{<a}\setminus s)$（在**学生**下算，不需要教师 logits），按 $\Delta_s$ 在步内排名映射到 $v_s\in[\phi,1]$，$\phi=0.1$，死区 $\tau_{\text{dz}}=0.05$ nats；动作段与 step 段 token 权重钉死为 1。
  - **角色非对称锚**：$\gamma_i=1$ 在推理/计划/记忆 token 上，$\gamma_i\approx0$ 在动作 token 上 → 动作自由跟教师，措辞被拉回学生先验。
  - 【实测】42% 的片段 $\Delta_s<0$（即"这段话让学生更不确定正确动作"），它们不被 mask，只是被排到最低权重 $\phi$。
- 超参【实测】：全参微调，lr **1e-5** cosine，warmup ratio 0.1，**2 epochs**，context 20,480，effective batch 16，bf16 + ZeRO-3；主实验 KL 系数 **β=0.03**（Fig. 5 扫 β∈{0, 0.03, 0.3, 3}，分别锚 rationale / 锚全部 token / 不加 KL；正文只给图，我无法读出最优 β 的确切数值，只知道主表用 0.03）。

**对你们的意义【推断】**：Student Re-style Edit（28.2）< BC(TW)（29.4）< WebKD（39.8）说明 —— **"让学生自己重写教师的纠正"不是好主意**；有效的是"让教师写进学生的风格"+"按对动作的贡献给 token 加权"+"只锚住措辞不锚动作"。

### 1.3 CoT-Proxy（2611.33148，Cross-Format Transfer for Distilling Long-Horizon Policies）—— AppWorld + Qwen3-4B 的完整配方
**这是唯一一篇给出 AppWorld + Qwen3-4B + LoRA 完整可复现配方的论文**【实测】：
- Adapter：LoRA **rank 16、alpha 32、全部 linear 层、无 dropout**；bf16 base + fp32 adapter。
- Optimizer：AdamW，**lr 3e-5**，2 步 warmup 后常数，grad clip 1.0。
- Update：**20 条样本/步 = 17 教师 + 3 replay（15%）**，逐条梯度累积。
- Exposure：**教师样本过 8 遍**（AppWorld 128 步更新）。
- Objective：教师样本 CE + replay 样本 **KL 到初始模型**（LoRA 关掉 adapter 即得 $p_{\text{init}}$，只需多一次 forward），两项各自按自己的 token 数归一化。
- Replay pool：**初始学生在域外 prompt 上的 1000 条生成**（另留 100 条做 KL 探针）。
- 训练样本 = 一整条教师轨迹，loss 覆盖每个完整 assistant turn；context 32,768。
- 评测：thinking on，temp 0.6 / top-p 0.95 / top-k 20，50 步上限，8192 output token/turn。

**【实测】AppWorld test-normal（168 任务 / 56 场景，TGC%，3 seed 均值）**：

| 训练目标 | Qwen3-4B TGC | Qwen3-32B TGC |
|---|---|---|
| 初始 | 7.3 ±1.9 | 11.5 |
| action-only（think 块留空，只监督动作） | 17.9 ±1.6 | 25.4 |
| full-CoT（模仿教师推理+动作） | 29.2 ±3.3 | — |
| **CoT-proxy（空 think + 教师推理的两句摘要放在 think 块外）** | **34.5 ±3.7** | — |

**【实测】三条对你们极其重要的消融**：
1. **replay 域**：把 replay 换成"初始学生在 AppWorld 训练任务上的 1000 条生成"（域内），full-CoT 29.2→**11.1**，action-only 17.9→**7.3（= 初始模型）**，CoT-proxy 34.5→**8.3**。作者解释："Regularizing toward the initial model on the target domain holds the student's policy on that domain in place, which is exactly what training is meant to change."
2. **保留教师可见文本**（不把响应裁成纯动作）：full-CoT 29.2→28.2，CoT-proxy 掉 10–12 点，**action-only 掉到 ~5%，低于初始 7.3%**。
3. **replay 比例**：无 replay 时 full-CoT 的 AIME 从 74.7 掉到 68.9，held-out KL 从 0.003 涨到 0.042 nats/token；加 replay 后消失，且任务成功率小幅上升（28.2→29.2 / 14.3→17.9 / 29.4→34.5，差异在 seed 噪声内）。

**对你们的意义【推断】**：你们的 L4 与"保留教师可见文本"最接近 —— 它是**唯一被证明会掉到初始模型以下**的写法。而"只保留解析后的动作、推理留空"能涨 10.6pp。

### 1.4 IRPO（2404.14367，Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data）
【实测+理论】把方法沿三轴分类（on-policy 采样 / 样本复用 / negative gradient），结论：**用 on-policy 采样或"负梯度"（把某些回复的似然往下压）的方法，系统性优于离线 + 纯最大似然目标**。理论上把两者统一为 mode-seeking 目标：mode-seeking 能在 categorical 分布上**快速把概率质量搬到特定 bin**，而 mode-covering（= SFT 的最大似然）要把所有高奖励模式都抬起来，搬得慢。
**【推断】**：你们现在的做法（只对 $a^\star$ 做 CE）是纯 mode-covering 的极端；17 条样本、1 epoch 的预算下，它既搬不动质量，又把 $a^\star$ 里与学生分布冲突的 token 强行拉高 —— 这正是"NLL 降了但行为没变好"的机制解释。

### 1.5 Likelihood displacement（2410.08847，Unintentional Unalignment）
【实测】DPO 训练中**被选回复的似然经常下降**，概率质量被搬到语义相反的回复上（Llama-3-8B 拒答率 74.4%→33.4%）。理论给出 **CHES 分数**（centered hidden embedding similarity）：chosen 与 rejected 的隐状态嵌入越相似，displacement 越严重。
【实测】**按 CHES 过滤样本比"在 loss 里加 SFT 项"更有效**（§6）。
**【推断】**：你们的 $a^\star$ 与学生自己的 argmax 有 86% 重合 —— 用 CHES 的语言说，这是**极高相似度的偏好对**，正是 likelihood displacement 的高危区。如果将来做 DPO，必须先算 CHES 并过滤；也可以直接把它当作"这一对该不该用来做偏好学习"的判据。

---

## 2. 偏好 / 对比式内化配方（你们问题 1）

### 2.1 DMPO（2406.14868，Direct Multi-Turn Preference Optimization for Language Agents）
多轮 DPO 的核心问题是配分函数消不掉 + chosen/rejected 长度差。做法：把 policy 约束换成 **state-action occupancy measure 约束**，并在 Bradley-Terry 里加**长度归一化**。
【实测】超参：参考模型 SFT 用 batch 64、lr ∈ {1e-5, 2e-5, 3e-5}、3% warmup + cosine；DMPO 阶段 batch 32，**β ∈ {0.1…0.9} 网格搜索**，**γ ∈ {0.1…0.99}**。折扣函数 $\phi(t,T)=\gamma^t(1-\gamma^{T-t})/(1-\gamma^T)$ 随 t 递减。
【实测】γ 的规律：**噪声数据用小 γ，干净数据用大 γ**；DPO 的性能随"劣轨迹长度"增加而快速下降，DMPO 因为前段权重高而稳健。
【推断】你们只有 17 对、且 $a^\star$ 与失败动作长度差可能很大 → 直接套 DMPO 的长度归一化（把每条轨迹的 log-ratio 除以自己的长度）是最小改动。

### 2.2 Agentic-DPO（2607.10601）—— 最贴近"失败动作 vs 修复动作"的现成配方
【实测】做法：**离线**。在每个专家状态 $s_t$ 上，用当前学生**采样一步**动作作为 negative，专家动作作为 positive，构成 state-conditioned 偏好对；不需要环境 rollout、不需要 reward model。
【实测】超参：
- **β = 0.008（固定）**，配长度缩放 **$\beta_{\text{eff}}=\beta/\max(|a^+|,|a^-|)^\alpha$，α = 0.5**；同一组值用于 Qwen3.5-2B/4B/9B、Gemma3-4B 和三个 benchmark。
- 目标 $\mathcal{L}=\mathcal{L}_{\text{ADPO}}+\lambda\mathcal{L}_{\text{SFT}}$（**SFT anchor 不可省**：防止压低 negative 时把专家动作的概率一起压掉）。
- **SFT warm-up 是承重项**：去掉后两个 backbone 准确率都掉到 **0.0%**，因为学生样本漂出动作 schema、产生无法评分的字符串。
- 负样本刷新轮数 R 与模型规模相关：**9B 一轮就够**，2B 需要更多。
- 【实测】τ-bench retail：Qwen3.5-9B 21.7% → **41.4%**，与 GRPO（40.0%）在 CI 内持平；ETO（整条轨迹 DPO）标准差 ±11.8，说明整轨迹偏好学习方差极大。
- 【实测·理论】Prop 1：**在初始化处，步级对比梯度与 SFT 梯度在 logit 空间共线**（$\nabla\mathcal{L}_{\text{con}}=\frac{\beta}{2}(\pi_{\text{ref}}-q_s)$，$\nabla\mathcal{L}_{\text{SFT}}=(\pi_{\text{ref}}-q_s)$，合成 $(\lambda+\beta/2)(\pi_{\text{ref}}-q_s)$）。

**【推断】这条对你们最重要**：既然在 $\theta_0$ 处 DPO 的梯度方向 ≈ SFT 的梯度方向，那么"换成 DPO 就不会重蹈覆辙"是**错的** —— 第一步的更新几乎是同一个方向。DPO 的价值来自**训练过程中的比值形式**（自动抑制已经很高的概率、只对还没拉开差距的 pair 施力），所以必须多轮 + 刷新负样本，单轮 17 对的 DPO ≈ 单轮 17 条的 SFT。

### 2.3 LEAP（2410.05434，本地精读笔记 g5）—— 反向证据
【实测】ALFWorld，1 轮，Llama3-8B，LoRA r=128 / 1 epoch / lr 3e-5：ID 上 **SFT 96.4 > KTO 87.1 > DPO 74.3（β=0.1 与 0.01 都是 74.3）**；OOD 上 91.0 / 88.1 / 71.6。
【推断】LEAP 的 SFT 之所以没崩，是因为它的特权教师只改写"reason + action"、且学生是 LoRA r=128 全量 3257 个游戏；你们只有 17 条。规模差 2 个数量级时不能照搬"偏好方法更差"的结论，但也不能指望 DPO 救场。

### 2.4 负梯度 / unlikelihood 的可用结论
- IRPO（2404.14367）【实测】：负梯度让离线方法收敛更快，是"mode-seeking"的一种。
- HINT 的 RL(hint)（把教师-学生 divergence 压成每轮一个 process reward）在 4B 上 31.4/17.5/60.1，**低于** token 级 Hint（34.9/19.6/68.8）【实测】→ **不要把 token 级信号压成标量**。

---

## 3. 拒绝采样 / RFT / 自蒸馏在 agent 轨迹上的配方（你们问题 2）

### 3.1 JudgeMix（2611.16174）—— AppWorld 上"按学生是否已做对来重加权监督"
【实测】做法：目标模型先出动作 → judge（= 专家 GLM-5.1）二值判断是否合理 → 通过则保留学生动作继续 rollout，不通过则用专家动作替换并继续；同时把被拒的那一步**额外**做成"错误状态"样本（先执行错误动作、记录失败状态），用来教错误恢复。
【实测】**监督重加权（式 3.3/3.4）**：$\omega_t = w$ 若 judge 认为学生动作本来是对的，$\omega_t = 1$ 若学生错了；损失 $-\mathbb{E}[\omega_t\log\pi_\theta(a_t^\star|h_t)]$。
- **w 的扫描（AppWorld，Fig. 2）**：Qwen3.5-**9B** 上 w 越小越好，**峰值在 w=0**（学生做对的步完全不给监督）；Qwen3.5-**2B** 上**甜点在 w=0.5**。作者解释：弱模型即使动作对，推理路径可能次优，部分覆盖仍有收益。
- 【实测】加"错误恢复数据"：2B 上 AppWorld Test-N 33.4→**40.9**、Test-C 18.3→**23.3**；9B 上 77.5→78.7 / 68.2→69.8。
- 【实测】judge 引导的干预比 DAgger 随机干预的轨迹 pass@1 高 **27 点**。
- 【实测】SFT 超参（AppWorld）：**全参**、AdamW、线性 warmup（总步数 1%）后衰减到 0、weight decay 0.01、grad clip 1.0、max len 32,768、batch 1 + 序列打包、**lr 1e-5、10 epochs**。评测 pass@1 取 8 次平均。
- 【实测】去掉 task verifier（不按成功过滤轨迹）后 JudgeMix 仍领先，但 Expert Demonstrations / Step-level RFT 掉得更多。

**【推断】对你们是"第 0 号建议"**：你们的 $a^\star$ 在 86% 的 token 上与学生 argmax 一致 —— 这正是 JudgeMix 说的"已经做对、不该覆盖"的部分。**在 token 级做同样的事**（只在 argmax 分叉处给损失）是把 w=0 推到 token 粒度，文献里没有直接做过，但机制完全一致。

### 3.2 HinT-SD（2605.17873）—— AppWorld + Qwen3-4B-Instruct + LoRA，**不写 $a^\star$，只在自己的 token 上蒸馏**
【实测】流程：失败轨迹 → analyzer（策略自己）选出 ≤3 个 failure-relevant 步 + 每步一条 <3 句的纠正反馈 → 对选中的步 $i\in\mathcal{I}$，把反馈 $f_i$ 拼进历史当作**特权上下文**，用**同一个策略**当教师，在**学生自己采样的动作 token** 上做 token 级蒸馏：
$$\sum_{i\in\mathcal{I}}\sum_{t=1}^{|a_i|} D_{\mathrm{KL}}\big(\pi_\theta(\cdot|h_i,a_{i,<t})\ \big\|\ \mathrm{sg}[\pi_\theta(\cdot|h_i,f_i,a_{i,<t})]\big)$$
即"无反馈的自己 → 有反馈的自己"，**完全不引入教师写的动作**。
【实测】超参：**Qwen3-4B-Instruct-2507**；LoRA 只加在 **query / value**，**r=32、α=64、dropout 0.05**；AdamW，**lr 3e-6（AppWorld）/ 5e-6（BFCL）**，线性调度，warmup 前 5%；**4 rollouts/任务、15 epochs**；每条失败轨迹最多 3 个目标步。
【实测】结果：AppWorld **Avg@4 9.74 → 18.46，Best@4 19.32 → 31.11**（最强 baseline 9.74）；BFCL v3 Avg@4 31.56→41.88。每步训练时间比"每轮都给反馈"的 baseline 少 2.26×。
【实测】目标步分布：36.7% 在 1–3 轮，44.8% 在 4–8 轮，18.5% 在 9+；随训练推进，9+ 的比例从 14.0% 升到 24.5%。
【实测】对照 SDPO（教师带全局反馈但**蒸馏整条失败轨迹**）会"把纠正性监督稀释到无关或已经正确的动作上"。

**【推断】**：HinT-SD 是你们"最小编辑 + 学生自己重写"这条路的**最强现成实现**——但它连"学生重写"都不需要，直接在学生原动作上做 KL。它的风险是需要教师/学生同权重（你们有，Qwen3-4B 自教完全可行），且反馈质量决定一切。

### 3.3 HINT（2606.11559）的"反馈质量"教训
【实测】SFT(hint) 差的一个具体原因：**约三分之一的 reflection 是错的或空洞的**（§5.3），而 SFT 会把每一条都当成目标。Hint 之所以稳，是因为 reflection 只当**特权上下文**、不当 label。
【推断】你们 L4 的 33 条 $a^\star$ 里很可能也有相当比例是"通过了环境验证但不是学生能学的东西"或"教师措辞"；需要先做一次 $a^\star$ 质量分层（是否环境验证通过 / 是否与学生 argmax 高重合 / NLL 分布）。

### 3.4 EEF（2504.13145，Exploring Expert Failures Improves LLM Agent Tuning）
【实测】RFT 的问题：专家主要在简单子任务上成功，RFT 天然偏向简单场景，复杂子任务始终 OOD。作者从**失败的专家轨迹**里挑出"有益动作"加入训练集，并**细致剔除可能有害的动作**以防污染。WebShop 62% 胜率 vs RFT 53.6% vs GPT-4 35.6%；SciWorld 超过 81。
【推断】"失败轨迹里挑有益动作 + 剔除有害动作"与你们的 L0–L4 阶梯同构；它强调**过滤是必要步骤**，与 OEC 的重复过滤、CoT-Proxy 的"裁掉可见文本"一致。

---

## 4. "最小编辑 / 学生自己重写"（你们问题 3）

**【实测】最直接的量化对比（WebKD 2610.19834，Gemma-4 E4B，TimeWarp v6）**：
- 教师接管（OEC 式 off-policy takeover）：**34.3**
- 教师改写 + 教师风格，uniform SFT：**17.48**（Table 2）
- 教师改写 + **学生自己重写成自己的风格**（Student Re-style Edit，学生 on-policy 训练）：**28.2**
- 教师改写 + **教师被要求用学生风格写**（K=3 in-context 风格范例）：**39.8**
- 学生自己改自己（Self/Student Edit）：**23.0**

结论【实测】：**"让学生自己重写" < "教师用学生风格写"**；两者都 >> "教师用自己的风格写"。
【实测】WebKD 还给了机制：per-token log-PPL 1.13（学生自己）/ 1.90（教师原始）/ 1.25（风格化），且 premium 集中在 rationale 而非 action。

**【实测】另一条"不写动作"的路线**：
- ActionOPD（2610.19820）：**不需要复现教师的推理**，也不需要教师 logits；在学生访问的状态上，学生和黑盒教师各采样动作，用**语义一致度**给学生的动作打奖励，PPO 优化。Qwen3-4B / Qwen3-8B × 两个教师，100 步、每步 64 个任务起点、**N=4 学生候选、K=3 教师样本、frequency bonus λ=0.5**；四个 OOD benchmark 平均 **+3.3~6.9pp**（含 AppWorld Normal/Challenge）。学生采样 T=0.6/p=0.95/k=20。
- CoT-Proxy（2611.33148）：**动作可以逐字学，但推理块必须留空**（学生推理时自己写），这是"cross-format transfer"。
- HinT-SD / HINT：**完全不学教师动作**，只在学生自己的 token 上做 KL。

**【推断】排序**：如果只能改一处，改 **"不监督学生已经会写的部分"**（JudgeMix 式重加权 / WebKD 式 token 加权 / CoT-Proxy 式裁剪），而不是"让学生重写"。学生重写在 WebKD 里被实测为负收益。

---

## 5. 完整专家模仿为什么有害 + 它们的替代做法（你们问题 4）

| 工作 | 现象【实测】 | 作者给的解释 | 替代做法 |
|---|---|---|---|
| HINT 2606.11559 | SD(demo) 低于未训练模型（27.2→22.5 / 21.8→17.4） | 教师看得到示范里**后面的动作**，于是按"是否匹配示范"而不是"这一步是否正确"打分 | 压缩 hindsight：只给"这一轮哪里错了"的诊断，不给后面的动作；且只在 token 级用 |
| CoT-Proxy 2611.33148 | 保留教师可见文本 → action-only 5.0% < 初始 7.3% | 学生的推理风格被教师的可见文本污染 | 只保留解析后的动作，think 块留空；或放两句摘要到 think 块**外** |
| JudgeMix 2611.16174 | uniform 监督"不必要地覆盖模型已经正确的动作" | 覆盖正确行为 = 制造分布偏移 | 按 judge 的步级判断重加权（9B 最优 w=0，2B 最优 w=0.5） |
| LEAP 2410.05434（本地笔记） | 特权程度倒 U：π¹ 73.1% / π³ ~91% / π⁵ 5.22% | "可实现"比"正确"更重要 | 用 $\pi\propto\pi^E(\cdot|s)\cdot\pi^E(\cdot|h)^\lambda$ 重加权（论文**没有实现**） |
| Yu et al. / Harness-Zero（本地笔记 g1） | 78.0→63.1（7 任务全降）；98.6%→15% | 专家能读学生读不到的信息 | 负对照；必须做 |
| IRPO 2404.14367 | max-likelihood = mode-covering，搬质量慢 | 理论上 | on-policy 采样或负梯度 |

**【推断】综合解释"学会了动作但任务没提升"**：这些工作的共同机制不是"学不会"，而是**监督量与学生的可实现分布不匹配** —— 要么监督里含学生部署时看不到的信息（LEAP 的特权、SD(demo) 的未来动作、CoT-Proxy 的教师可见文本），要么监督覆盖了学生本来正确的部分（JudgeMix），要么 loss 被最陌生的 token 主导（WebKD）。三者都会让"NLL 下降"与"行为改善"脱钩。你们的 86% argmax 重合 + 第 0 token 分叉，属于第三类 + 第二类的混合。

---

## 6. LoRA-SFT 在 4B 级、1 epoch、<50 条样本时的已知坑（你们问题 5）

**【实测】可直接抄的 4B 级 LoRA 设置（全部来自 AppWorld 或同级 agent 任务）**：

| 来源 | 模型 | LoRA | lr | epochs/passes | 其他 |
|---|---|---|---|---|---|
| CoT-Proxy 2611.33148 | Qwen3-4B-Thinking-2507 | r=16, α=32, **所有 linear**, dropout 0 | **3e-5** 常数（2 步 warmup），clip 1.0 | **8 passes**（128 步） | 15% 域外 replay 做 KL 锚；CE 与 KL 各按自己 token 数归一化 |
| HinT-SD 2605.17873 | Qwen3-4B-Instruct-2507 | **仅 q,v**，r=32, α=64, dropout 0.05 | **3e-6**（AppWorld）线性，warmup 5% | 15 epochs（rollout-based） | 4 rollouts/任务 |
| BubbleTune 2612.21547 | Qwen3-32B | q,k,v,o，r=16, α=32, B 零初始化 | **1e-4** 常数 | **2 epochs** | 16K token/优化步；**只对 assistant token 计 loss**；AppWorld 27.2%→33.4% |
| GCD 2610.25497 | Qwen3-4B-Base（全参）/ Llama-3.1-8B（LoRA r=64, lr 1e-4） | — | 全参 5e-5 / LoRA 1e-4 | **4 epochs** | effective batch 32，warmup + cosine 到 0，max len 2048 |
| LoRA-learns-less 2405.09673 | Llama-2-7B | 建议 **所有模块、r=256、α=2r** | 扫 **[1e-5, 5e-4]**；code 最优 5e-4，math 2e-4 | 2 epochs | LoRA 比 weight decay / dropout 更能防遗忘，且保持生成多样性 |

**已知坑（全部【实测】）**：
1. **lr 跨度极大**（3e-6 ~ 5e-4，差两个数量级），且 LoRA 对 lr 单调敏感直到发散（2405.09673 Fig. S1）→ 17 条样本 1 epoch 的实验，**必须先固定数据做一次 lr 扫描**，否则无法区分"配方无效"和"lr 没调"。
2. **域内 replay 会把学习抹掉**：CoT-Proxy 的域内 KL replay 让 action-only 掉回 7.3%（= 初始）。**【推断】**：你们"多训 1 epoch warm-start 数据 +5.9pp"是**CE rehearsal**（不是 KL-to-init），方向不同 —— 它把模型拉回 warm-start 策略，因此对"修复"是**抵消**作用。这可能正是"受训状态反而更差"的一部分原因：rehearsal 抵消了修复梯度，剩下的是 0.87% 预算的噪声。
3. **保留教师文本会掉到初始以下**（CoT-Proxy）。
4. **rank 不是主要因素，target modules 是**：只加 q,v（HinT-SD）能work，但 2405.09673 明确建议所有模块；rank 16–64 对 code 类任务不够。
5. **warmup 比例**：各家用 2 步 / 5% / 10%（WebKD 0.1）；17 条样本时 warmup 几乎等于整个训练，注意 warmup 步数不要吃掉全部预算。
6. **weight decay 0.01、grad clip 1.0** 是最常见的组合（JudgeMix / ReActOPSD / CoT-Proxy）。

---

## 7. AppWorld 上的训练配方汇总（你们问题 6）

| 工作 | 模型 | 训练方式 | AppWorld 结果【实测】 |
|---|---|---|---|
| CoT-Proxy 2611.33148 | Qwen3-4B-Thinking-2507 | LoRA r16 α32 lr3e-5，8 passes，15% 域外 KL replay | TGC 7.3 → 17.9（action-only）/ 29.2（full-CoT）/ **34.5**（CoT-proxy） |
| HinT-SD 2605.17873 | Qwen3-4B-Instruct-2507 | LoRA q,v r32 α64 lr3e-6，15 epochs，4 rollouts，≤3 目标步，token 级反向 KL 自蒸馏 | Avg@4 9.74 → **18.46**，Best@4 19.32 → **31.11** |
| JudgeMix 2611.16174 | Qwen3.5-2B / 9B | 全参 SFT lr1e-5 10 epochs + judge 引导混合 rollout + 按 judge 重加权（w=0.5 / w=0） | 2B Test-N 33.4→40.9（加错误恢复数据）；比 Expert Demonstrations 高 ≤8 点 |
| BubbleTune 2612.21547 | Qwen3-32B | LoRA q,k,v,o r16 α32 lr1e-4 2 epochs，只监督 assistant token，在线 in-serving | 27.2 → **33.4**（恢复 ACE 的 78% 增益，且不加 11K token playbook） |
| ActionOPD 2610.19820 | Qwen3-4B / 8B | PPO，100 步，64 任务起点/步，N=4 候选，K=3 教师样本，λ=0.5，语义动作一致度奖励 | 四 benchmark 平均 +3.3~6.9pp（含 AppWorld Normal/Challenge） |
| AnyTool-Agent 2612.12533 | 3 个 backbone | API 引导合成 + SFT，再 EGPO（GRPO + 参考匹配 + 执行反馈） | SFT avg@4 +10.26pp；EGPO 相对 vanilla GRPO +2.53~6.60pp |
| LOOP 2502.01600 | 32B | PPO 变体（无 value network，单份权重） | 比 o1 高 9pp（相对 15%） |
| CoT-Proxy（闭源教师） | Qwen3-4B | 同上，用 GPT-5.6 的 API reasoning summary 当 CoT-proxy | AppWorld **7% → 48%** |

**【推断】**：AppWorld + 4B 的 LoRA 训练里，"能涨"的配方有一个共同点 —— **监督只落在动作（而非教师措辞/推理）上，且要么用 token 级 KL、要么用域外 KL 锚防止漂移**。你们当前的 L4 全段 CE + 域内 rehearsal 恰好三条都不满足。

---

## 8. 针对你们 5 条硬约束的候选配方（按预期有效性排序）

### 方案 A（首选）：**token 级"只补分叉" + 教师风格化改写**（WebKD × JudgeMix 的最小组合）
**做法**
1. 对每条 $(失败前缀, a^\star)$，在 $\theta_0$ 下做 teacher forcing，找出 **argmax 与 $a^\star$ 不一致的 token 位置集合 $D$**（你们已有这个能力：命中率 86%，32/33 在位置 0）。
2. 损失只加在 $D$ 上（其余 token 权重 0），或用 WebKD 的 rank-map 权重：按片段对 $\log P(a^\star)$ 的 leave-one-out 贡献 $\Delta_s$ 排名，映射到 $[\phi,1]$，$\phi=0.1$，死区 0.05 nats。
3. 教师改写 $a^\star$ 时，在 prompt 里放 **K=3 条学生自己写的同类型动作**作为风格范例（从学生已成功轨迹里挖），要求"保持学生的格式与措辞习惯，只改决策"。
4. 加 **角色非对称 KL 锚**：对 $a^\star$ 中的"非动作/解释性" token 加 $\beta\cdot\mathrm{kl}_i$，$\beta=0.03$；动作 token 不锚。
5. LoRA：r=16、α=32、所有 linear、dropout 0；AdamW lr **3e-5** 常数、2 步 warmup、clip 1.0、wd 0.01；**8 passes**；每个 update 里混 **15% 域外**（非 AppWorld）学生自生成样本做 KL-to-init 锚。

**为什么排第一**：WebKD 在同一任务上把 17.48（教师风格 uniform SFT）提到 39.8；JudgeMix 的 w 扫描在 AppWorld 上独立验证了"已做对就不该覆盖"；CoT-Proxy 独立验证了 8 passes + 3e-5 + r16α32 + 15% 域外 replay 在 AppWorld/Qwen3-4B 上可用。
**风险**：① token 级 mask 后有效监督 token 可能只剩十几个，梯度方差大 → 需要更多条记录或更多 pass；② 风格范例会占教师 prompt 预算；③ 域外 replay pool 需要一次性生成（1000 条）。
**最便宜的验证**：**不需要重新生成任何数据**。用现有 33 条记录 + 已有的 argmax 分叉位置，先做 3 个 arm 的离线对比：(i) 现状全段 CE；(ii) 只在 $D$ 上 CE；(iii) $D$ 上 CE + 其余 token 上 KL-to-$\theta_0$。指标用 **held-out 动作级指标**（在 warm-start 数据上算 KL 漂移 + 在同一批状态上算 greedy 动作是否改变），先看 (ii) 是否比 (i) 的漂移小得多。这一步纯 CPU/1 GPU 几分钟。

### 方案 B：**不写 $a^\star$，改成"带反馈的自己 → 无反馈的自己" token 级 KL**（HinT-SD / HINT）
**做法**
1. 保留你们的 $k^\star$ 定位，但把 L4 的"教师写整段动作"换成"教师写 ≤3 句的纠正反馈 $f$"（HinT-SD 的 prompt 模板可直接改）。
2. 训练目标改为在**学生自己原来那个失败动作的 token** 上最小化 $D_{\mathrm{KL}}(\pi_\theta(\cdot|h,a_{<t})\|\mathrm{sg}[\pi_\theta(\cdot|h,f,a_{<t})])$，只对选中的步。
3. LoRA **仅 q,v**、r=32、α=64、dropout 0.05；AdamW **lr 3e-6**、线性、warmup 5%；多轮（15 epochs 量级，rollout-based）。

**为什么排第二**：这是文献里唯一在 **AppWorld + Qwen3-4B-Instruct + LoRA** 上把 Avg@4 翻倍（9.74→18.46）的配方，且完全绕开"$a^\star$ 发不出来"的问题（因为根本不用 $a^\star$）。HINT 的对照实验也证明它显著优于"模仿纠正动作"（SFT(hint)）。
**风险**：① 需要教师与学生同权重（你们满足）；② 反馈质量决定一切（HINT 实测 ~1/3 reflection 错或空洞）；③ 训练是 rollout-based，成本远高于你们的离线 17 条；④ 反馈是自然语言，不是可执行动作，需要额外验证它确实能让续写成功（你们已有 $\hat Q\ge\beta$ 判据，正好复用）。
**最便宜的验证**：拿现有 33 条记录，**只做前向**：算 $\log\pi_{\theta_0}(a_{\text{fail}}|h,f)-\log\pi_{\theta_0}(a_{\text{fail}}|h)$ 的分布（HinT-SD/AHEAD 用的 $\delta$）。如果 $\delta$ 在多数记录上明显为正，说明"带反馈的自己"确实更接近正确动作，方案 B 有信号；如果 $\delta\approx0$ 或为负，直接放弃。这一步不需要训练。

### 方案 C：**插入重审标记，把第 0 token 的分叉合法化**（ReActOPSD）
**做法**
1. 训练样本改为 `失败前缀（含学生自己的推理） + <RETHINK> + a^\star`，只监督 `<RETHINK>` 和 $a^\star$；`<RETHINK>` 用二值交叉熵（ReActOPSD 用 $\lambda_b=0.1$ 平衡），后缀 loss 按 token 数归一化。
2. 全参或 LoRA，lr 2e-6（ReActOPSD 的 supervised init）~ 1e-5（WebKD），AdamW wd 0.01，cosine + warmup。
3. 评测时**不预填**标记，让模型自主触发；同时报一组"强制预填 `<RETHINK>`"的上限诊断。

**为什么排第三**：它直接针对你们最奇特的观察（32/33 在第 0 个 token 分叉）。ReActOPSD 实测：固定错误推理前缀时，强制触发把"合适动作率"从 8.17% 提到 78.85%，而自主触发只到 30.77% —— 说明**标记本身携带了大部分收益**。同时它的消融显示"去掉参考动作监督、只留标记"只掉 3.58pp，即**标记比动作监督更重要**。
**风险**：① 部署时模型可能不触发标记（ReActOPSD 自主触发只有 30.77%）；② 会改变输出格式，需要在 harness 里允许该 token；③ 与你们"部署时无任何帮助"的评测口径有轻微冲突（标记是模型自己发的，不是外部帮助，但需要在论文里说清）。
**最便宜的验证**：**零训练**。在现有 33 条记录上，直接在失败前缀后预填 `<RETHINK>`（可以是任意罕见 token，例如复用你们已有的某个特殊分隔符），测 teacher forcing 下 $a^\star$ 的 NLL 与 argmax 命中率是否比不预填时显著改善。如果 NLL 从 142 nats 掉到几十、命中率从 86% 升到 95%+，方案 C 的机制就成立。

### 方案 D：**换成偏好式内化，但必须多轮 + 长度归一化 + CHES 过滤**
**做法**
1. pair = ($a^\star$, 学生自己在同一状态的失败动作)，用 **DMPO 式长度归一化**或 Agentic-DPO 的 $\beta_{\text{eff}}=\beta/\max(|a^+|,|a^-|)^{0.5}$，$\beta$ 从 **0.008~0.1** 起步（Agentic-DPO 用 0.008 固定；DMPO 在 0.1–0.9 网格搜索）。
2. **必须加 SFT anchor**（$\lambda>0$），否则压低 rejected 时会把 $a^\star$ 的概率一起压掉（likelihood displacement）。
3. **必须多轮刷新负样本**（Agentic-DPO：9B 一轮够，2B 需要更多），单轮 17 对 ≈ 单轮 SFT（Prop 1：初始化处两者梯度共线）。
4. 先算 **CHES 分数**并过滤高相似对 —— 你们的 pair 有 86% token 重合，是 displacement 高危区。
5. 必须有 SFT warm-up（Agentic-DPO 实测去掉后准确率 0.0%，schema 崩掉）。

**为什么排最后**：机制上最"正确"（mode-seeking），但 Agentic-DPO 的 Prop 1 说明它在 $\theta_0$ 处的第一步与 SFT 同向，而你们的样本量（17 对）根本不够跑多轮；LEAP 在 ALFWorld 上还实测 DPO(74.3) < SFT(96.4)。
**风险**：单轮小样本 DPO 极可能只是"SFT + 一点负梯度"，把问题从"推不动"变成"推错方向"；长度归一化会进一步缩小有效梯度。
**最便宜的验证**：先只做 CHES 与 $\Delta=\log\pi(a^\star)-\log\pi(a_{\text{fail}})$ 的**离线统计**。如果 $\Delta$ 在多数 pair 上已经 >0（DMPO 的 $\sigma[\Phi(\tau^l)-\Phi(\tau^w)]$ 接近 0），DPO 的梯度本来就接近零，方案 D 直接排除。

---

## 9. 我建议的执行顺序（最便宜 → 最贵）

1. **（纯前向，几分钟）** 在 33 条记录上测三件事：① 预填 `<RETHINK>` 后 $a^\star$ 的 NLL/argmax 命中率变化（验方案 C 机制）；② 带反馈 $f$ 与不带反馈时 $\log\pi(a_{\text{fail}})$ 的差 $\delta$（验方案 B 信号）；③ $\Delta=\log\pi(a^\star)-\log\pi(a_{\text{fail}})$ 与 CHES（验方案 D 是否值得）。
2. **（CPU 级，几分钟）** 用现有记录 + 现有 argmax 分叉位置，离线比三种 loss 的**梯度范数与 KL 漂移**：全段 CE / 只在分叉处 CE / 分叉处 CE + 其余 KL-to-$\theta_0$。这一步能直接判断"是不是 loss 形式导致的漂移"，不需要跑评测。
3. **（1 GPU，小）** 做一次 lr 扫描（3e-6 / 1e-5 / 3e-5 / 1e-4）× 固定数据的 LoRA 训练，用 held-out 动作级指标（warm-start 数据上的 KL、同一批状态上的 greedy 动作变化率）而不是任务成功率 —— 你们的成功率信号（12.50% vs 14.71%，n=34/17）根本分辨不了配方差异。
4. **（贵）** 只有在 1–3 都指向同一方向后，才重跑 AppWorld 评测；并且按 Few Teacher Steps 的口径补 **C_i / C_tr 双成本轴**，否则"修复样本 vs 多训 1 epoch warm-start"的对比在预算上不可比。

## 10. 明确的信息缺口

- WebKD Fig. 5 的 β 最优值我读不出确切数字（HTML 表格被拆散），只知主表用 **β=0.03**，扫描范围 {0, 0.03, 0.3, 3}。
- ActionOPD 的 optimizer lr 未在可解析的正文/附录表格中提取到（表 8 只给采样设置）。
- 没有任何一篇论文**直接**做过"只在 argmax 分叉 token 上加 SFT 损失"这个消融 —— 方案 A 的第 1 步是我的组合推断，最接近的证据是 JudgeMix 的步级 w 与 WebKD 的片段级 $\Delta_s$ 排名。
- arXiv ID 2404.04509 在本环境不是 RHO-1；RHO-1 的正确 ID 是 **2404.07965**（"Rho-1: Not All Tokens Are What You Need"），其"参考模型 excess loss + token 级选择"思路与方案 A 的 token 加权同源，但我这次没有抓全文核对具体比例。
