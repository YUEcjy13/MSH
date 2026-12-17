# MSH 全方法框架设计（实现版 v1，2026-12-15）

> 状态：实现设计，不启动实验。数值超参只作初始值，最终由 P1 校准。
> 理论口径以 `MSH_CoEvolution_Research_Proposal.md` 为准；本文件补充工程接口、数据结构和外化实现。

## 0. 目标与约束

实现一个完整的三方协同进化系统：

- 学生策略 $\pi_\theta$：Qwen3-4B-Instruct + LoRA，vLLM 部署；
- 部署 harness $H_t$：$H_0$ 加可审计组件，部署时存在；
- 教学 harness $\mathcal G_t$：教师模型 + 定位器 + 帮助模板 + 审计，只在训练期存在；
- 共享画像 $\Phi_t$、成本账本、组件档案、教学版本档案。

硬约束：

1. 不在方法实现完成前启动 GPU 实验；
2. train 用于诊断/训练；dev_val 只给教学 harness（其修复轨迹只用于教学/P1 统计，**不得进入 SFT**）；dev_sel 只做模型/部署 harness 接受；test 只最终报告一次；
3. 任何组件/模板改动必须实测接受，不能手写补丁；
4. 所有 artifact 写入 `runs/full/`、`data/full/`，旧 smoke 不参与。

## 1. 形式化状态

一轮开始时的状态：

$$
\mathcal S_t=(\theta_t,H_t,\mathcal G_t,\Phi_t,\mathcal A_t,\mathcal B_t)
$$

- $\theta_t$：学生权重/LoRA；
- $H_t$：部署 harness（组件集合）；
- $\mathcal G_t$：教学 harness 版本（模板集合）；
- $\Phi_t$：失败簇画像；
- $\mathcal A_t$：组件/教学版本档案（接受、拒绝、剪枝、回滚）；
- $\mathcal B_t$：成本账本（环境步、教师 token、scorer 前向、训练 GPU 秒）。

一轮七步：

1. 诊断：在 train 上 rollout，教学 harness 修复失败，更新 $\Phi_t$；
2. 分流：每簇 → internalize / externalize / defer；
3. 更新模型：内化簇的拼接数据 + 自然成功轨迹 → 加权 SFT → $\theta_{t+1}$；
4. 更新部署 harness：剪枝 → 外化组件 → 重试档案 → 结构性组件搜索 → $H_{t+1}$；
5. 更新教学 harness：dev_val 上重建 $\mathcal S_{\rm val}$，优化 $\mathrm{Cov}-\lambda\bar\kappa$ → $\mathcal G_{t+1}$；
6. 报告：$J(\theta_{t+1},H_{t+1})$、$J(\theta_{t+1},H_0)$、$I_t$、画像、成本；
7. 停止判断。

## 2. 模块图

```text
msh/
  artifacts.py      运行目录、版本、manifest、只读归档
  budget.py         四轴成本账本
  trace.py          Trajectory / Step
  students.py       Student / vLLM / API
  kappa.py          Scorer / kappa
  agent.py          H0 ReactCodeAgent + harness 应用
  harness.py        DeploymentHarness / Component / Trigger / RecoveryHook
  ladder.py         TeachingHarness / L0-L4
  repair.py         MSH repair / iterative
  cluster.py        失败簇、帮助文本聚类、n_min 合并/拆分
  profile.py        画像统计 Rep/Cov/kappa/Dep/ext_gain/retention
  routing.py        分流规则
  externalize.py    外化组件生成、审计、接受、剪枝、重试、档案
  search.py         GEPA 式搜索内核（组件/模板候选，非全局 prompt）
  teaching_evolution.py  教学 harness 版本提议与接受
  round.py          七步编排器、2x2 评测、停止条件
  baselines.py      P2/P3/P4 基线注册表
```

## 3. 部署 harness 与外化（重点）

### 3.1 和 GEPA 的区别

GEPA 优化一个全局候选（通常是 prompt 模块集合），用验证集分数做 Pareto/接受。MSH 的外化不是“全局 prompt 搜索”，而是：

- **来源受限**：候选组件必须来自某个失败簇的最小充分帮助，或来自受预算约束的结构性搜索；
- **状态局部**：组件带触发条件，只在相关状态/错误签名后生效，不做全局注入；
- **簇级决策**：先由 $\bar\kappa_c$、可部署性、外化收益决定 externalize，再生成组件；
- **部署语义**：组件必须只用部署时可得的信息，不能读参考解、测试断言、未来轨迹；
- **可剪枝**：模型学会后按 $\Delta^{\rm prune}$ 剪枝，组件进入档案，可重试；
- **训练一致性**：用 $H_t$ 生成训练数据时，删除同簇组件注入的文本，避免“看到组件才会做”。

因此：GEPA 只作为**搜索内核**（提议、Pareto、预算、接受接口），外化的候选空间、触发、接受和剪枝由 MSH 自己定义。

### 3.2 组件 schema

```python
Component(
  id, kind, text,
  cluster,                 # 来源失败簇
  source,                  # msh_externalized | structural_search
  active,
  added_round,
  trigger=Trigger(...),    # 何时生效
  scope=Scope(...),        # 任务/阶段/步范围
  provenance=Provenance(...),  # 来源状态、帮助样本、kappa、deployability
  acceptance=Acceptance(...),  # dev_sel 增益、CI、成本、回归
  retention=None,
  meta={}
)
```

`kind`：

- `prompt_rule`：任务开始前的规则，但必须有 `trigger.task_features` 限定，不能无条件全局；
- `check_hook`：动作前/观测后提示，默认只提示不拦截；
- `observation_format`：长输出/分页/表格的读取提示；
- `structural`：状态跟踪、进度账本、规划协议等，由结构性搜索产生。

`Trigger` 字段：

- `error_pattern`：observation 的 regex；
- `after`：命中次数；
- `phase`：`start | before_action | after_observation | before_submit`；
- `task_features`：app 名、API 名、任务关键词等（可选）；
- `cluster`：只在该簇状态生效；
- `max_fires`：每条轨迹最多触发次数，防止刷屏。

`Scope`：`task_ids`、`scenario_prefix`、`split`；默认空表示所有任务，但必须由 trigger 限定。

### 3.3 候选生成

输入：簇 $c$ 的修复记录（至少 $n_{\min}$ 个状态）、最小充分帮助文本、$\bar\kappa_c$、D1–D4、外化收益。

步骤：

1. 按帮助文本嵌入/词面相似度聚类；相似度过低则拆簇；样本少于 $n_{\min}$ 合并/暂缓；
2. 从簇内帮助提取共同模式：错误签名、被忽略的约束、需要的观测格式；
3. 生成 1–3 个候选组件，必须是**最小 coherent 修改**；
4. 泄漏审计：不能含参考解具体值、测试断言、学生未见过的实体；
5. 可部署性审计 D1–D4；
6. 组件进入候选档案，等待接受检验。

### 3.4 接受规则

对每个候选组件 $j$：

$$
\hat G^{\rm ext}_j=J(\theta,H_0\cup\{j\})-J(\theta,H_0)
$$

在**全量 dev_sel** 上按场景配对 bootstrap；接受条件：

- $\hat G^{\rm ext}_j$ 的 95% CI 下界 $>0$；
- 任一场景/簇的退化不超过评测噪声（预设 $\delta_{\rm reg}$）；
- 额外 token/延迟成本在预算内；
- 泄漏审计为 0。

不接受则进入 rejected archive，记录模型版本和失败原因；模型更新后可重试。

### 3.5 剪枝与保留

组件 $j$ 来自簇 $c$。当：

- 不带组件时 $\bar\kappa_c$ 降到 $\kappa_{\max}$ 以下；
- 行为保留率 $R_c$ 达到阈值；
- $\Delta^{\rm prune}_j=J(\theta,H\setminus\{j\})-J(\theta,H)$ 的 CI 下界 $>-\delta_{\rm prune}$；

则剪枝，组件进入 archive。剪枝前必须做 retention test；剪枝后 $J$ 不能显著下降。

### 3.6 组件感知的训练数据

训练视角必须保留决定性动作 $a^\star$。完整拼接轨迹超过上下文预算时，不能用无约束 head+tail 截断；应使用决定性步感知截断，或 Repair-Only 记录（合法前缀作为上下文，只监督 $a^\star$，把动作放在序列末尾）。full-splice 仍是正式方法对照；Repair-Only 是数据构造修复/消融，不改变 MSH 理论。

用 $H_t$ 生成内化簇 $c$ 的训练轨迹时：

- 删除 $H_t$ 中来源为 $c$ 的组件注入的文本；
- 其他簇的组件保留（部署时仍存在）；
- 若删除后轨迹不自洽，只监督代码部分或丢弃；
- 记录每个样本的 `component_ids_removed`，用于行为保留率分析。

## 4. 教学 harness 的进化

### 4.1 版本对象

`TeachingVersion`：locator/$L_1$/$L_2$/$L_3$ 模板、$K$、输出格式、每档读取的信息集合。执行器、审计、$\kappa$ 固定。

### 4.2 每轮流程

1. 用当前 $(\theta_{t+1},H_{t+1})$ 在 dev_val 上采样，取 20–30 条失败，得到 $\mathcal S_{\rm val}$；
2. 当前 $\mathcal G$ 在 $\mathcal S_{\rm val}$ 上跑完整修复，记录：未修复、$\hat\kappa$ 偏高、泄漏被拦；
3. 教师作为提议器，**一次只改一处**，产生 $\mathcal G'$；
4. $\mathcal G$ 与 $\mathcal G'$ 在同批轨迹、同 seed 下各跑一遍；
5. 接受条件：$\mathrm{Cov}-\lambda\bar\kappa$ 的配对 bootstrap CI 下界 $>0$，且 $\mathrm{Leak}=0$；
6. 每轮 3–5 次提议；被拒版本进入档案。

GEPA 在这里只做提议/Pareto/预算；每轮 $\theta$ 变化，旧分数矩阵作废，Pareto 前沿必须重建。

## 5. 分流

每个簇：

- $\bar\kappa_c\le\kappa_{\max}$ → internalize；
- $\bar\kappa_c>\kappa_{\max}$、$\mathrm{Dep}_c=1$、$\hat G^{\rm ext}_c$ CI 下界 $>0$ → externalize；
- 否则 defer。

允许过渡外化：先外化 + 同时内化；模型学会后剪枝。每轮重做，可反向。

## 6. 编排器

`RoundRunner`：

```python
run_round(state) ->
  diagnose() -> profile
  route() -> decisions
  update_model() -> theta_next, train_stats
  update_deployment_harness() -> H_next, component_events
  update_teaching_harness() -> G_next, teaching_events
  evaluate_2x2() -> J(theta,H), J(theta,H0), I_t
  stop_or_continue() -> bool
```

每一步都写 manifest 和成本账本；失败可回滚到上一状态。没有通过接受规则的改动不得进入下一轮。

## 7. Artifact 布局

```text
runs/full/<run_id>/
  round_000/
    state.json
    profile.json
    routing.json
    model/...
    harness.json
    teaching.json
    eval/
    costs.json
  manifest.json
data/full/<run_id>/
  rollouts/
  repairs/
  sft/
```

`run_id` 由日期、commit、配置 hash 生成；所有输入输出可追溯。

## 8. 实现顺序

1. `artifacts.py`、`budget.py`：状态、版本、成本；
2. `cluster.py`、`profile.py`：画像与聚类；
3. `harness.py` 扩展：trigger/scope/provenance/acceptance/archive；
4. `externalize.py`：候选生成、审计、接受、剪枝、重试；
5. `search.py`：GEPA 式搜索内核（本地适配，不依赖外部服务）；
6. `teaching_evolution.py`：教学版本提议/接受；
7. `round.py`：七步编排；
8. `baselines.py`：P2/P3/P4；
9. CPU 单测；全部通过后才接 GPU。

## 9. 验收（实现完成，不是实验结论）

- 每个模块有 schema 校验和单元测试；
- 组件/模板改动都能 dry-run，不需要 GPU；
- 2×2 评测、配对 bootstrap、成本账本可离线复算；
- 任意一轮可从 manifest 恢复；
- 没有硬编码的失败规则；
- 外化候选必须带 provenance 和 trigger，不能出现“全局无条件 prompt 规则”。

## 10. 待用户决定的实现选项（不阻塞代码骨架）

1. **教师 effort**：定位/归因用 `high`，帮助模板用 `low`，还是全部 `low`？
   - 建议：定位 high、帮助 low；先用同一批 10–20 个失败做 A/B，不直接全局切换。
2. **外化候选的接受预算**：每个候选都跑全量 dev_sel 30 题，还是先在同簇留出 5–10 题筛，再对通过者跑全量？
   - 建议：两阶段；第一阶段只筛明显负向，第二阶段做正式配对接受。
3. **prompt_rule 是否允许**：全局静态规则已证明有害；当前实现默认拒绝无 trigger 的 prompt_rule。
   - 建议：只允许带 task feature/trigger 的 prompt_rule；否则只用 check_hook/observation_format/structural。
4. **结构性组件的来源**：教师 GEPA 式提议，还是从状态跟踪/进度账本等固定模板搜索？
   - 建议：先固定模板 + GEPA 变体，避免开放代码生成带来的不可审计性。
5. **组件文本合成**：用教师 synthesizer 从簇内帮助合成，还是直接用代表帮助？
   - 当前实现两者都支持；建议默认教师合成，失败时回退代表帮助，二者都过同一审计。
6. **每轮 2×2 评测范围**：dev_sel 30 题的 4 个交叉单元成本较高；是否先用 10 场景×1 题筛选，最终轮再跑 30 题？
   - 建议：中间轮用分层 10 题，最终接受轮用完整 30 题；报告中明确口径。

## 11. 验证规模（实现完成后执行，不改变方法）

目标函数是 MSH 的有效性，不是省 GPU；教师 API 不按 GPU 计费，验证阶段可以多用。

- F0：完整 train 90 题 + dev_val 27 题，H0 全量 rollout；失败集用于诊断，不用前 5 题代替全量。
- F1：20–30 个失败状态（train + dev_val），$m=n=1$ 先跑通，$m=n=2$ 复核；覆盖 $L_0$–$L_4$ 与 multi-step。
- F2：10–20 个失败状态，同失败集、同 seed、同教师预算跑 MSH 与核心 baseline；至少 3 个训练/评测种子后再下结论。
- F3：用全部内化簇修复数据 + 自然成功轨迹做加权 SFT，dev_sel 30 题评测；与 canonical warm-start 0.533 做配对 bootstrap。
- F4：3 轮以上，每轮 dev_sel 30 题报 $J(\theta,H_0)$、$J(\theta,H)$、$I_t$；中间轮可先用分层 10 题筛选，最终接受轮必须 30 题。
- 教师 API 可扩大定位/反事实/帮助生成预算；GPU 只用于学生 rollout、SFT 和评测，先保证数据量足够，再优化成本。
