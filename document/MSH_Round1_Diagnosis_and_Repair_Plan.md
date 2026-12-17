# MSH Round1 训练异常：诊断、修复与实验推进指南

> **用途**：交给科研项目 Agent（Codex / Claude Code 等），在实际 MSH 仓库及实验服务器中进行代码审计、数据审计、最小验证、必要修复和后续实验设计。
>
> **日期**：2026-12-16  
> **理论依据**：`MSH_CoEvolution_Research_Proposal.md`（当前方法文档，尤其 §4.2–4.7、§5.1–5.2、§6.5–6.8、§7.1–7.6、§12.6）。  
> **现状依据**：用户提供的 warm-start → F0 → P1 → Round1 实验记录截图。  
> **证据边界**：本文没有直接读取服务器中的训练脚本、JSONL、adapter、运行日志或 Job 1969806 的结果。所有尚未实测的根因均是诊断假设；实验参数均为建议起点，不是已经证实的最优配置。

---

## 0. 给执行 Agent 的任务说明

你需要解决的不是单纯让 Round1 的 dev_sel 分数变高，而是查明为什么经过环境验证的 MSH 修复轨迹没有在第一次 LoRA-SFT 更新中转化为稳定的学生能力提升，并建立可复现、可归因的实验链路。

按以下原则开展工作：

1. **先取证，后修改；先验证工程正确性，再判断方法有效性。** 不要把 Loss=4.001 直接定性为训练 bug，也不要把 TGC 下降一题直接定性为 MSH 失败。
2. 保留 canonical warm-start adapter、现有 Round1 adapter、原始轨迹、配置、日志和旧代码版本。创建新实验目录和可追溯 manifest，禁止覆盖历史结果或悄悄替换基线。
3. 先读取现有 Job 1969806 的真实状态、日志、配置和输出，复用已有计算，避免重复提交无意义 GPU 作业。
4. 优先执行 CPU/少量 GPU 前向检查和短程过拟合；只有当前阶段验收通过，才进行下一阶段训练。不得为了追求正向结果反复试验 test。
5. 不擅自修改 MSH 核心定义、帮助阶梯、修复距离理论、数据划分、评测口径或模型架构。可以修复已确认的实现错误；方法变体必须独立命名、保留原始方法作为对照。
6. 所有结果均以真实执行证据为准，明确区分 `confirmed`（确认）、`suspected`（怀疑）、`ruled_out`（已排除）、`not_tested`（未验证）。不得伪造数据、声称未执行的实验成功，或只汇报对方法有利的结果。
7. 如资源不足，优先完成 P0/A/B/C 阶段并报告阻塞原因。未经授权不启动大规模多种子训练、不升级依赖、不访问 test 参考解、不清理其他实验任务或占用不属于本项目的资源。

### 核心问题与优先级

| 优先级 | 任务 | 核心问题 |
|---|---|---|
| P0 | 冻结基线与实验取证 | 当前对比是否同口径？现有诊断 Job 已得到什么？ |
| P0 | Adapter、Loss、梯度累积审计 | 4.001 是真实 NLL、日志异常还是优化错误？ |
| P0 | 数据划分与轨迹合法性审计 | dev_val 是否混入 SFT？修复动作是否被截断或错标？ |
| P0 | Replay / Splice 修复 | 反事实状态和完整轨迹是否真实一致？ |
| P1 | 最小可学习性验证 | 学生能否学会固定的正确修复动作？ |
| P1 | 训练数据与监督策略消融 | 历史回放、当前成功、决定性动作权重是否合理？ |
| P1 | 配对评测及遗忘诊断 | 是否学会新能力但遗忘旧能力？还是随机波动？ |
| P2 | 扩大 P1、校准 κ、正式 RQ1 | MSH 是否比拒绝采样和固定档位更有效？ |
| P3 | 分流、外化和三方协同进化 | 在基础内化链路可靠后再验证完整系统 |

---

## 1. 当前实验事实与问题复盘

### 1.1 数据划分（AppWorld 0.1.3 实验记录）

| Split | 任务数 | 场景数 | 合法用途 | 参考解 |
|---|---:|---:|---|---|
| train | 90 | 30 | warm-start、失败诊断、修复数据生成、SFT | 按 MSH 档位规则开放；warm-start 未使用 |
| dev_val | 27 | 9 | 教学 harness 的失败集及教学策略评测 | 仅教学 harness 按档位规则开放 |
| dev_sel | 30 | 10 | 模型及部署 harness 选择、验收 | 关闭 |
| test_normal | 168 | 56 | 方法锁定后的最终报告 | 关闭 |
| test_challenge | 417 | 139 | 方法锁定后的最终报告 | 关闭 |

截图报告 test 尚未使用。Agent 必须核查真实 split manifest 与 task_id / scenario_id，不能仅相信文件名或样本自报 split。

### 1.2 Warm-start（canonical 起点 θ₀）

- 采样策略：DeepSeek-V4-Flash API，H₀ simplified ReAct code agent；train 上三次采样，只保留成功轨迹。
- 221 条成功轨迹，覆盖 82 个唯一 train 任务；对本地 Qwen3 来说，它们属于外部示范数据，不是当前学生自己生成的轨迹。
- 数据：`data/sft/warmstart_train_combined3_plan.jsonl`。
- 模型：Qwen3-4B-Instruct-2507，LoRA r=16、alpha=32、dropout=0.05；3 epochs、84 步、约 70 分钟。
- 上下文 12288；head+tail 截断，头部最多 4096 token；仅监督 assistant token；保留自然语言规划，移除 `<soapnote>`、`<think>` 等标签（具体处理方式需查看代码）。
- 报告 train_loss≈0.533；dev_sel TGC=16/30=0.5333，SGC=3/10=0.30；27 completed、3 max_steps。
- Adapter：`runs/sft/warmstart_4b_clean_3ep_12k`。
- 早期 8B base + 1 epoch + 8192 上下文只测试 3 题，结果 0/3，并出现伪造完成；轨迹长度中位数 10259，77% 超过 8192。头部截断丢掉 complete_task 是已报告的重要问题，但模型、训练轮数、长度同时变化，不能据此单独归因于模型大小或截断。

### 1.3 F0 正式失败集

- 使用 canonical adapter + H₀；train 90 + dev_val 27，max_steps=40、seed=100。
- 推理 prompt budget=32768，生成 budget=3000；保留 system/task 与近期 observation，截断中间历史并插入 `[Context note]`。
- train：45/90 成功、45 失败（37 completed 但 verifier 失败，8 max_steps）；SGC=0.20。
- dev_val：15/27 成功、12 失败（11 completed 但 verifier 失败，1 max_steps）；SGC≈0.111。
- 正式结果 0 context 错误，7 条轨迹触发 32K 截断。
- 失败清单：`runs/full/failures/train.json`、`runs/full/failures/devval.json`。
- 已报告修复 tokenizer 长度 bug：`apply_chat_template(tokenize=True)` 在当时的调用方式返回 BatchEncoding，原 `len(ids)` 取到的是字典键数而非 token 数。旧 F0 的 31 条轨迹已归档，不应混入正式数据。
- **额外核查**：warm-start 的 dev_sel 评测是否也使用了修复后的 context manager、相同 H₀ 版本和相同 rollout 配置？若不同，需要在统一评测协议下重新评测 θ₀ 与 Round1；禁止将 harness 修复收益或损失误归因给模型。

### 1.4 P1 单步修复统计

- 57 条失败中选择 24 个状态：16 train + 8 dev_val，每个场景最多一个，优先包含 max_steps。
- 记录：`runs/full/p1/selected.json`、`runs/full/p1/src/`。
- 学生为 θ₀，H₀，L₀–L₄；先 m=n=1 再 m=n=2；kappa_max=10 仅记录、不拦截；定位教师 high effort、帮助生成 low effort。
- Locator 24000 token 时出现 JSON 截断；已报告提高至 48000 并解析失败重试一次。需核查重试样本与信息来源记录。

| 指标 | m=n=1 | m=n=2 |
|---|---:|---:|
| 原始 repaired | 18/24 (75%) | 20/24 (83.3%) |
| multi_step | 6 | 4 |
| 排除 replay mismatch 后 | 17/24 (70.8%) | 18/24 (75%) |
| 档位分布 | L₀=9, L₁=1, L₂=1, L₄=7（原始18条） | L₀=10, L₂=5, L₄=3（干净18条） |
| mismatch | b119b1f_2，replay_mismatch=[46] | 68ee2c9_1 (L₀), 6ea6792_1 (L₄) |

注意：两列档位分布的过滤口径不同，m=n=1 的干净档位分布需要从明细重算，不可把表中原始数直接视为干净数。

迭代修复：对 6 个 multi_step 状态最多修 3 步，4 条报告 repaired，2 条仍 multi_step；仅 cf6abd2_1 (L₁)、383cbac_1 (L₄) 两条干净，其余两条 mismatch。去重后未新增干净状态。

P1 支持单步修复值得研究，超过方案 §7.6 中 30% 的初始工程门槛，但不能证明 MSH 的内化能力、κ 预测能力或优于其他帮助策略。样本为分层且偏向 max_steps，不宜直接推广为所有失败的修复率。

### 1.5 Round1 SFT 异常

- 数据：`data/full/round1_mix.jsonl`；m=n=2 的 18 条干净修复轨迹 + 迭代修复记录，过滤 mismatch、按 task_id 去重，最终仍 18 条，repeat=3；与 221 条 warm-start 混合，共 275 条记录。
- warm-start 样本权重 1；修复动作 token 权重 exp(-κ̄/Tw)，Tw=1；其他被监督 token 权重 1。
- `--init-adapter runs/sft/warmstart_4b_clean_3ep_12k`；1 epoch、12288 上下文、batch size=1、gradient_accumulation_steps=8、35 步、约 30 分钟。
- 输出：`runs/full/round1_sft/adapter`。
- train_loss=4.001，报告分段 4.16→3.70；warm-start 报告 0.533。
- 已检查两个代表样本的监督 token（base 824、extra 1719）、权重和标签覆盖，adapter B 范数变化约20%。这些检查不等价于确认整个训练集、权重对齐、adapter 初始化与梯度计算正确；也不能将两个样本的长度当成全量均值。
- dev_sel TGC=15/30=0.50，SGC=2/10=0.20；28 completed、2 max_steps。暂未晋升，未进入 F2 baseline / 外化 / 路由 / 三方完整进化。

### 1.6 当前诊断 Job

Job 1969806 已提交三组 1-step 对照：旧数据 + canonical init、混合数据 + canonical init、旧数据 + fresh LoRA。先查看该作业是否完成，提取零步/一步 Loss、配置、训练器实现、样本选择、日志记录方式与梯度指标。若已有充分证据，复用结果；若未提供正交控制，补充第 3 节的诊断矩阵。

---

## 2. 阶段 A0：冻结实验资产、统一评测口径

先定位真正的仓库目录与训练入口，不假设脚本名称。可用 `git status`、`git rev-parse HEAD`、`rg` 搜索 `WeightedTrainer`、`compute_loss`、`init_adapter`、`PeftModel.from_pretrained`、`gradient_accumulation_steps`、`round1_mix`、`replay_mismatch`、`apply_chat_template` 等符号。

生成一份诊断 manifest，至少包含：

- 代码 SHA、工作区变更、实际运行命令、环境版本（Python、PyTorch、Transformers、PEFT、Accelerate、训练后端）、GPU、精度/量化、分布式配置。
- base checkpoint 精确版本、tokenizer/chat template、adapter 路径及哈希、active adapter、LoRA 参数、是否 merge、可训练参数清单。
- 优化器、scheduler、LR、warmup、batch size、grad accumulation、梯度裁剪、seed、checkpoint 保存策略。
- 数据文件哈希、split manifest、原始轨迹来源、修复参数、重复策略、截断策略、监督 mask、κ 单位与权重公式。
- H₀ 版本、context manager、max_steps、prompt/generation budget、采样温度/top_p/top_k、任务与场景清单、rollout seed、verifier 版本。
- 原始训练日志、按 step 的 loss/grad norm/LR、评测逐任务结果及停止原因。

**验收**：能够明确重建两个 checkpoint 的实际训练和推理配置；列出所有不一致项。对 H₀ 或推理配置不同的结果标记不可直接比较，并安排统一配置的配对复测。

---

## 3. 阶段 A1：定位 Loss=4.001 的根因（最高优先级）

### 3.1 核心假设与证据边界

4.001 / 8 ≈ 0.5001，与 warm-start 报告的 0.533 接近，同时 Round1 的梯度累积恰好为 8。这是值得优先排查的数字线索，**不是**梯度累积错误的证据。两次 train_loss 的记录时点、数据、权重、分母、训练器均可能不同。必须在同一 checkpoint、同一 tokenized batch、零参数更新下比较真实 NLL。

| 假设 | 如何确认/排除 |
|---|---|
| H1：自定义 WeightedTrainer 的 Loss 分母或 shift 错误 | 权重全1，与原生 CE 对比；检查 numerator/denominator |
| H2：梯度累积或日志累计错误 | 同一有效 batch，accum=1 与 8 的梯度/更新及日志对比 |
| H3：adapter 续训未正确继承 θ₀ | 原加载路径与续训路径零更新 logits 等价测试 |
| H4：数据序列化、mask、截断或上下文不一致 | 固定轨迹逐 token 检查；旧数据在两套预处理路径下比较 |
| H5：修复数据本身更难或分布不同 | 仅前向，分数据源/前缀/修复/后缀分别计算 NLL |
| H6：LR、优化器重置或梯度冲突导致实际退化 | 零步正确但更新后旧数据 NLL 或行为明显退化 |

### 3.2 Adapter 零更新等价性

使用相同 base、tokenizer、dtype、attention mask、device/量化设置和固定输入；关闭 dropout（eval mode），执行：

- A：canonical adapter 原评测加载方式。
- B：Round1 的 `--init-adapter` 加载方式，在任何 optimizer.step 之前。
- C：fresh LoRA 或禁用 adapter 的 base，作为负对照。

对 A/B/C 记录有效位置 logits 最大绝对差、平均差、逐 token NLL、原生模型 CE、adapter state_dict 哈希、激活状态、可训练参数及固定样本预测。A/B 应在相同数值精度允许的误差内一致；C 用于检验测试是否能区分 adapter。不要要求不同 kernel/量化设置之间 bitwise 相同，应报告误差容限依据。

检查项：

- `PeftModel.from_pretrained(base, adapter_path, is_trainable=True)` 或当前 PEFT 版本对应的合法续训 API。
- 不得加载后重新 `get_peft_model()` 覆盖、禁用或意外切换 adapter；检查 merge/unmerge、target_modules、modules_to_save、保存路径。
- 检查 optimizer param_groups 是否实际包含预期的 LoRA 参数；反向后检查 grad 非空、有限且数值合理；一步后检查 A/B 矩阵实际更新。
- adapter B 范数变化只能说明存在更新，不能证明初始化正确或模型学习有效。
- 保存后的 Round1 adapter 用独立推理路径 reload，再与训练结束时的模型 logits 对比。

### 3.3 加权 Loss 参考实现与不变量

原方法 §4.6 式 (3) 是对普通动作与修复动作加权的序列 NLL。训练实现必须明确 token 级平均方式。下面是**单个 batch 的诊断参考代码**，不是可直接替换分布式 Trainer 的最终实现：

```python
import torch
import torch.nn.functional as F

def reference_weighted_loss(logits, labels, weights, normalize_by='weights'):
    # decoder-only LM: position t predicts token t+1
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    shift_weights = weights[:, 1:].float()
    valid = shift_labels.ne(-100)
    if not valid.any():
        raise ValueError('no supervised tokens')
    if not torch.isfinite(shift_weights[valid]).all():
        raise ValueError('non-finite token weights')
    if (shift_weights[valid] < 0).any():
        raise ValueError('negative token weights')
    token_loss = F.cross_entropy(
        shift_logits.transpose(1, 2), shift_labels,
        reduction='none', ignore_index=-100,
    )
    effective_weights = torch.where(valid, shift_weights, 0.0)
    numerator = (token_loss * effective_weights).sum()
    denominator = (effective_weights.sum() if normalize_by == 'weights'
                   else valid.sum())
    if denominator.item() <= 0:
        raise ValueError('invalid normalization denominator')
    return numerator / denominator, numerator, denominator
```

两种常见归一化（需明确并固定，不得混用）：

- `sum(w_i*m_i*CE_i)/sum(w_i*m_i)`：有效权重归一化。
- `sum(w_i*m_i*CE_i)/sum(m_i)`：监督 token 数归一化，使降低权重能够降低总体目标的绝对贡献。

若采用第一种，纯修复 batch 内所有 token 权重相同会被分母抵消；batch size=1 时尤其需要注意。无论选哪一种，梯度累积的目标都应基于**整个有效 batch 的总分子/总分母**（若设计为 token 平均），不能盲目平均不同长度 micro-batch 的均值。

必须实际查看安装版本的 `Trainer.compute_loss`、`training_step`、`accelerator.backward`、`num_items_in_batch`、`model_accepts_loss_kwargs` 等相关路径（如存在），验证 Trainer 是否会再次缩放 loss。不要假设所有版本行为相同；在 DDP 下还需考虑跨 rank 有效 token/权重之和和梯度平均因子。

单元测试至少覆盖：

| 测试 | 验收标准 |
|---|---|
| 全权重1 | 与相同 logits、相同监督位置的原生 CE 一致 |
| 手算小张量（2–4 个目标 token） | 自定义 loss 与手算值一致 |
| Causal shift | labels、weights、repair_mask 同步右移，logits 左移 |
| Ignore mask | 修改 labels=-100 的权重不影响结果 |
| padding、空监督样本 | padding 不计 loss；空监督可明确报错/跳过且有统计 |
| 长短样本混合 | 分母符合明确的 token 平均或样本平均协议 |
| 非有限 κ、负估计 κ | 不静默产生 NaN；原方法权重 exp(-max(κ̄,0)/Tw)，负估计值同时单独记录 |
| 权重缩放与零权重 | 行为符合选定分母定义，未监督 token 不产生梯度 |

### 3.4 梯度累积及日志验证

用完全相同的 8 个固定样本、相同初始化、关闭 dropout，比较：一次性等效 batch（若显存不足，逐样本累积参考分子梯度后统一除总分母）vs 实际 Trainer accumulation=8。禁用随机采样与 scheduler 差异，保证只执行一次 optimizer.step；分别记录 clipping 前后 grad norm、梯度方向/相对误差、LoRA 参数更新量和日志 loss。测试短尾 accumulation（275 条数据最后不足8个样本）是否同样正确。

必须区分：

1. 模型原生 CE（unweighted NLL）。
2. 单个 micro-batch 加权 CE。
3. 跨有效 batch 实际用于反传的目标。
4. Trainer 显示/记录的 loss（可能是求和或窗口平均）。

如果只有日志异常，修复日志而不要随意调整优化算法；如果梯度也异常，修复真实训练目标和缩放。AdamW 中梯度缩放8倍不等同于 LR 放大8倍（自适应矩、epsilon、裁剪等都会影响结果）。必须实测。

### 3.5 诊断矩阵（补足现有 Job）

| ID | 初始化 | 固定输入 | Loss | 说明 |
|---|---|---|---|---|
| D1 | 原 canonical 加载 | 旧样本 W | 原生 CE | 参考 |
| D2 | Round1 续训加载 | 与 D1 完全相同的 token tensor | 原生 CE | adapter 等价性 |
| D3 | 同 D2 | 同 W | Weighted，全1 | loss 实现 |
| D4 | 同 D2 | 同8个固定样本 | Weighted，全1/真实权重；accum=1/8 | 梯度、日志、分母 |
| D5 | 同 D2 | 干净 train 修复样本 R | 原生 CE | 修复数据难度 |
| D6 | 同 D2 | 同 R | Weighted，真实权重 | 权重影响 |
| D7 | fresh LoRA | 同 W | 原生 CE | 负对照 |
| D8 | 同 D2 | 同一旧原始 JSONL 记录，经 warm-start/round1 两套预处理 | 原生 CE | 预处理差异 |

D1/D2/D3/D5/D6/D7/D8 先只做前向；D4 及短程训练对照再反向。记录 raw per-token NLL 分布及按来源、动作区域的平均值，不只看 batch loss。

判断：D1≠D2 优先 adapter；D2≠D3 优先 loss；D4 不等价优先梯度累计；D8 差异追溯 chat template/labels；若上述正常而 D5 明显高，审计修复数据与模型分布；若零步正常但更新后旧 NLL 上升，才重点调查 LR、遗忘及梯度冲突。各假设可能同时成立。

**阶段验收**：定位实际异常或证明 4.001 来自可解释的不同统计/数据分布；保存数值证据、修复 diff 和回归测试，确保无未解释的梯度缩放错误。不能要求修复数据 NLL 必须等于0.533。

---

## 4. 阶段 B：训练数据、Replay 与 Splice 审计

### 4.1 P0 阻塞项：dev_val 是否混入 Round1 SFT

当前 P1 仅有16个 train 状态和8个 dev_val 状态，最终去重后18条修复轨迹。如果这18条全部来自上述24个状态，且每个 task_id 最多保留一条，则至少2条来自 dev_val。截图未展示 split 过滤步骤，必须核实真实数据，不应直接宣称已确认泄漏。

执行：

- 遍历 `data/full/round1_mix.jsonl` 的所有记录，追溯原始 task_id、scenario_id、split、源轨迹、修复档位、repair_id、repeat index；按唯一记录和实际训练记录分别统计来源。
- 由可信 split manifest 反查 task_id；对未知 ID、重复冲突、跨场景划分、旧 F0 归档混入立即报错。
- Round1 正式 SFT 只能包含 train。dev_val 只用于教学 harness 留出评测，dev_sel 只用于模型和部署 harness 的选择与验收，test 不参与开发。
- 若确认混入 dev_val，将现有 Round1 标记为 exploratory/invalid_for_official_protocol，从未受影响的 canonical θ₀ 重新训练；不能仅删除 JSONL 中污染样本后沿用已训练的 Round1 adapter。
- dev_val 数据混入不等价于 test 泄漏，也不代表 dev_sel 已被污染，但会破坏教学 harness 留出评测的独立性。若已有组件或教学版本基于污染模型得到，追溯并标明影响范围。

建议新增数据构建硬断言（字段以真实 schema 为准）：

```python
for record in training_records:
    task_id = resolve_task_id(record)
    assert split_manifest[task_id] == 'train', task_id
    assert not record_has_unresolved_replay_mismatch(record), task_id
    assert provenance_is_complete(record), task_id
```

### 4.2 Replay mismatch：不要只过滤，更要找到根因

MSH 的反事实验证要求原始决定性状态 s 与前缀重放后的 s' 等价。当前 `repaired=True` 但 `replay_mismatch` 存在，说明不能只看最终 verifier 是否通过。方法文档 §7.6 P0 明确要求前缀重放100%一致、拼接轨迹通过复验。

优先审计 b119b1f_2、68ee2c9_1、6ea6792_1，以及迭代修复中的两条 mismatch（从实际记录读取 ID）。定位第一个分叉点，不要只比较最终结果。

| 类型 | 检查内容 | 处理 |
|---|---|---|
| 文本表示差异 | JSON key 顺序、无语义日志、浮点格式等 | 仅在证明不影响模型可见语义与环境执行后，使用有记录的规范化比较 |
| 环境状态差异 | 初始数据库、变更记录、任务状态、时间、随机数、外部依赖 | 修复重置和隔离，重建前缀 |
| Python 执行状态差异 | 局部/全局变量、函数、import、随机状态、执行异常 | 检查是否完整顺序重放；必要时恢复完整可复现状态 |
| Context 差异 | observation、上下文压缩、角色消息、tokenizer、帮助注入残留 | 比较模型真实输入；不能仅比较数据库 |
| Splice 差异 | 修复动作与旧后缀混拼、旧 observation 被复用、停止标记不一致 | 从修复后状态重新生成后缀；记录真实执行输出 |
| Verifier 差异 | 原修复通过但完整重放失败 | 隔离样本，定位原因，不得放宽 verifier |

每个修复分支必须从相同、隔离的初始环境开始，避免不同 L 档、不同候选、重复续写之间共享可变状态。记录 seed、时间状态、环境版本及前缀代码，验证分支间无污染。

推荐流程：

```text
原始失败轨迹 + k* + 环境 manifest
  -> reset / replay prefix
  -> 核查环境状态、执行状态、学生可见状态
  -> 在该状态生成并执行修复动作
  -> 移除临时帮助，使用真实 observation 无帮助续写
  -> verifier=1
  -> 从初始环境独立执行完整拼接轨迹
  -> verifier=1 + 状态/观测一致性 + 数据审计通过
  -> 可进入正式训练候选池
```

注意：完整 replay 是对已记录动作序列的重新执行，不是要求学生在随机采样下逐 token 重现整条生成轨迹。独立无帮助续写复验则另行估计 Q。二者不能混为一谈。

如果只是帮助产生时的临时上下文不同，必须保证最终训练上下文正是计算无帮助 log probability 时的合法上下文（或者明确记录训练视角的变化）。不要用语义规范化掩盖真正的状态差异。修复 replay 基础设施后，重新验证受影响的旧记录与对应 κ、修复率，不能直接复用旧统计。

### 4.3 Head+tail 截断、标签、权重和训练视角

Warm-start 已有 complete_task 被截掉的历史问题。Round1 的 12K 训练窗口与 F0/P1 的 32K 推理窗口可能造成训练-部署视角不一致；普通 head+tail 还可能切掉决定性动作及其必要证据。

对全部唯一修复轨迹以及旧数据抽样执行 token 级审计；不要仅打印两个样本。按训练前/后记录：

| 字段 | 检查目的 |
|---|---|
| original_tokens / retained_tokens | 截断程度、实际输入长度 |
| role spans / assistant mask / special tokens | 消息边界和监督合法性 |
| repair_turn_idx / repair_token_span | 决定性动作位置是否映射正确 |
| original/retained repair tokens | 是否完整保留纠错监督 |
| prefix / repair / suffix supervised tokens | 各区域有效监督信号 |
| per-region weight sum / CE sum | 权重分母、真实 NLL 贡献 |
| complete_task retained | 是否保留合法终止动作 |
| relevant observations and dependencies | 变量、API 结果和任务约束是否仍可见 |
| help residue / source info policy | 去掉帮助后是否仍引用特权信息或不可获得值 |
| prompt hash at scoring and at training | κ 的评分视角与 SFT 视角是否一致 |

实现要求：

- 先完成轨迹拼接和帮助处理，再按最终 tokenizer/chat template 生成 token span；不能沿用旧索引。
- 检查 assistant 标签、special token、padding、截断、shift 和修复权重严格对齐。必要时 decode 出带 mask 标记的可读样本供人工审计（避免泄露敏感数据）。
- 不得盲目按 token 直接切断角色消息、代码块或 API 结果；切断会造成训练时不存在的虚构上下文。
- 若思考文本引用训练期帮助，按原方法 §4.6 对该部分做 mask，仅在剩余代码动作仍然部署合法时保留；若代码直接依赖不可获得的 ID/金额/答案等，必须剔除或重新生成，不是 mask 思考文本就能解决。
- 对迭代修复的每个修复 turn 保留独立索引、κ 与权重；核对整轨迹的汇总距离仅用于需要它的指标，不要误将多步总距离赋给每个 token。

推荐实现两个独立版本（先保留原始版本）：

**方案 A：决定性步感知截断（Decisive-Step-Aware Truncation）**。保留 system/task、修复动作、合法消息边界及必要观测历史；若无法在预算内保证合法性，则过滤样本或单独使用可承受的更长上下文，不要默默拼出虚构状态。

**方案 B：按 assistant turn 构造训练样本（优先用于 Repair-Only 控制）**。每个监督 turn 的输入由实际部署 context manager 构建，完整保留目标动作；前面的 assistant 内容作为条件而非监督。对于 32K 视角无法在 12K 等价表达的样本，记录不匹配并剔除/调整训练长度。若使用压缩后的新视角，需重新评价该视角下的 NLL 与 κ，不能宣称仍然在原 s 上训练。

### 4.4 数据验收清单

每条正式修复样本必须：

- [ ] 来自 train，task_id/scenario_id 可追溯。
- [ ] 与 canonical 学生、H₀、环境版本和实际采样配置一致。
- [ ] 原始前缀可完整重放，决定性状态等价。
- [ ] 修复动作确实执行，观测真实，后缀不含临时帮助。
- [ ] 完整拼接轨迹独立重放通过 verifier，无未解释的 mismatch。
- [ ] 不含禁读信息、帮助身份泄漏或不可获得的具体值。
- [ ] 所有决定性动作及其必要上下文完整保留。
- [ ] chat template、labels、repair mask、weights 对齐。
- [ ] κ 计算的原始值、单位、采样配置及权重可追溯。
- [ ] 重复、去重、过滤原因均可统计；所有失败记录保留用于描述性统计。

**阶段验收**：正式训练集所有记录通过硬约束；输出逐条审计台账和异常示例；对无法修复的 mismatch 保持隔离，而不是降低验收标准。若新 replay 逻辑改变修复结果，重新生成对应数据和统计。

---

## 5. 阶段 C：最小可学习性正向控制

在 Adapter/Loss/Replay/数据审计通过后，先做一个小实验，不要立刻扩到数百条数据。

### 5.1 实验设计

- 选4–8条干净、来源明确、上下文合法的 train 修复轨迹，尽量包含 L₀ 与 L₁–L₄ 样本，以及不同修复类型。若可用数据不足，报告实际数量。
- 从同一个 canonical θ₀ 初始化；冻结 H₀；暂时关闭 κ 加权（全部决定性动作权重=1）。
- **Repair-Only**：原始前缀作为上下文，非修复 token labels=-100；只监督真实修复动作，保留正确终止 token（如属于该动作）。
- 先测零步的决定性动作 NLL；短程训练并保存多个 checkpoint；避免仅凭 train loss 判定。
- 建议从 LR=1e-5 或 2e-5、LoRA 原参数、max_grad_norm=1.0 起步；若短程过拟合测试未学会，可在受控条件下增加步数或调整 LR，不能先宣告方法失败。
- 在固定原状态 s 下，使用无帮助 rollout，比较训练前后正确行为出现率、独立续写 verifier 成功率，并报告实际采样预算和结果；保留一小批非训练状态用于回归检测（仅作为诊断，不使用 test）。

### 5.2 解释结果

| 观察 | 解释及后续动作 |
|---|---|
| NLL 未明显下降，梯度不正常 | 回到阶段 A，排查实现/优化 |
| NLL 下降但实际动作执行不正确 | 检查解码、监督内容、上下文或记忆式拟合 |
| 固定训练状态修复成功率上升，留出状态不变 | 已证明局部可学，尚未证明泛化；增加多样性 |
| 局部恢复上升，旧成功状态下降 | 可能存在遗忘/梯度冲突；设计 rehearsal |
| 固定状态、留出状态均改善 | 有初步内化证据，进入受控 Round1 |

**验收**：存在可复现的决定性动作 NLL 降低，并观察其与无帮助行为恢复的关系；若 NLL 降低却没有行为收益，作为真实结果记录，不得强行宣布通过。训练样本的过拟合成功不是泛化证据。

---

## 6. 阶段 D：重新设计 Round1 数据配比与训练目标

### 6.1 当前数据比例为什么可能不合理

221条历史示范 + 18条修复重复3次 = 275条训练记录，历史记录占80.36%，修复记录占19.64%。注意：这不是唯一任务比例、监督 token 比例或梯度贡献比例。

原方法对学生前缀、后缀监督权重1，对决定性动作使用 exp(-max(κ̄,0)/Tw)，因此纠错信号可能被三次稀释：历史回放、轨迹中的非决定性 token、修复动作降权。

仅作量级示意：假设824、1719是两类样本平均监督长度（目前只知道是两个代表样本，必须重算），每个修复动作150 token，L₀之外8条修复，平均 κ̄=0.5，repeat=3，则：

```text
原始监督 token = 221*824 + 18*3*1719 = 274930
全部决定性动作 = 18*3*150 = 8100 (约2.95%)
L1–L4 决定性动作 = 8*3*150 = 3600 (约1.31%)
L1–L4 加权监督量 = 3600*exp(-0.5) ≈ 2184 (约0.79%)
```

这些只是基于假设的监督量估计，不是实测梯度比例。高 NLL token 可能有更强梯度；实际应记录按区域的 token 数、权重和、NLL 及可选梯度范数。若实际样本是 train-only 子集，需按真实档位和长度重算。

### 6.2 L₀ 不能直接视为无效数据

L₀ 成功说明模型概率分布支持该正确行为，但不说明模型能稳定产生它。拒绝采样 SFT 可以提高正确动作概率。

- L₀-only：验证决定性步拒绝采样的价值。
- Assisted-only（L₁–L₄）：验证外部帮助引出的行为能否内化。
- Full MSH：验证完整帮助阶梯。
- Whole-trajectory rejection SFT：验证定位/局部修复相较整轨迹重采样的额外价值。
- Fixed L₄：验证最小充分帮助相较教师直接纠错的价值。

RQ1 应按 L₀ 在统一预算内可修/不可修分组。由于帮助档位对应不同状态难度，不能简单比较天然 L₀ 样本与天然 L₄ 样本训练后的结果就宣称因果优势；应在同一批状态上比较候选档位，并报告共同可修集合、覆盖差异与总预算下的效果。

### 6.3 三类数据池及建议配比

当前 warm-start 轨迹来自 DeepSeek API，而当前学生是本地 Qwen3-4B，行为分布可能不同。建议将自然成功轨迹引入当前轮训练：

- D_repair：MSH 干净 train 修复轨迹，负责纠错。
- D_current：F0 中 θ₀ + H₀ 的45条 train 自然成功轨迹（先确认文件、verifier、上下文合法），负责巩固当前学生的策略。
- D_warm：221条历史示范的受控回放，负责保持初始化能力。

方法原文 §4.6、§6.6 已明确包含自然成功轨迹和跨轮聚合。引入 D_current 不需要改变核心方法。

可试的起始采样策略：按**有效监督 token 预算**分配40%修复、40%当前自然成功、20%历史回放。作为工程探索，不是最优比；同时保留原混合策略作为控制。建议比较修复占比20%/40%/60%等少量配置，其他两类按预先定义比例分配；不要根据 dev_sel 单次分数无止境搜索。

不要为了达到比例而过度复制极少数样本；增加不同失败状态与任务的多样性优先于重复次数。旧数据回放尽量按场景/错误类型/成功任务覆盖分层采样，避免少数任务垄断训练。

### 6.4 监督范围消融

| 训练变体 | 学生前缀 | 修复动作 | 成功后缀 | 作用 |
|---|---|---|---|---|
| Full-Splice（原始） | 权重1 | κ加权 | 权重1 | 原始方法对照 |
| Full-Unweighted | 权重1 | 权重1 | 权重1 | 隔离 κ 加权作用 |
| Repair-Only | 不计 loss | 权重1或κ加权（分别记录） | 不计 loss | 最大化直接纠错信号 |
| Repair+Suffix | 不计 loss | κ加权或权重1 | 权重1 | 避免强化失败前缀 |
| Balanced-Splice | 降权 | 决定性动作增强 | 权重1 | 平衡保持和纠错 |

“不计 loss”指保留合法前缀作为上下文，labels=-100，不是删掉必要历史。自然成功与回放数据保持其原有监督方式。

成功的完整拼接不代表每个前缀动作都值得监督：早期无效 API 试探、冗余步骤可能被强化；后缀经过成功筛选，其分布也不等于未条件化的原学生策略。这是需要实验检验的机制假设，不是已确认根因。Repair+Suffix 是值得优先测试的变体。

### 6.5 决定性动作增强监督（方法变体，不能悄悄替代原式）

保留原式 (3) 作为正式对照，另设：

```text
w_kappa(a*) = exp(-max(kappa_bar, 0)/T_w)
L_total = L_normal + lambda_dec * L_repair_weighted
```

其中 L_normal 与 L_repair_weighted 分别按明确的有效 token 数归一化，再以 lambda_dec 组合。示例：

```text
L_normal = sum(normal_mask * CE) / count(normal_mask)
L_repair_weighted = sum(repair_mask * w_kappa * CE) / count(repair_mask)
```

也可用有效权重分母，但需要单独命名并说明其对权重的抵消效应；若 batch 无某类 token，该项为零，避免除零。梯度累积需分别对有效 batch 的两个分子/分母正确聚合。两项独立归一化后的 lambda_dec=1 **不等于** 原 Full-Splice 的 token 全局均值目标，因此要保留单独实验臂。

建议先检验原式与统一权重、Repair-Only，再尝试增强监督（如原目标中的修复权重乘2或4，或分组目标按实际梯度量级选择小范围 lambda_dec）。不要同时改变所有参数，避免不可归因。

### 6.6 续训还是从基础模型重训

主线：canonical adapter 续训，继承 θ₀ 的能力，符合跨轮协同进化并节约 GPU。若 Round1 已污染或实现异常，从原 canonical 重新开始。对照：从相同 base 重新训练累计数据 D₀∪D₁，检验增量训练路径依赖；训练 token 和预算需要匹配或明确报告差异（从 base 学会 warm-start 本身需要额外预算）。累计重训同样可以实现跨轮数据进化，不应概念上排除。

推荐受控训练起点（实际以阶段 A/C 结果为准）：

| 项 | 起始建议 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507，保持 base/tokenizer 版本 |
| 初始化 | canonical adapter，验证等价后继续训练 |
| LoRA | r=16, alpha=32, dropout=0.05，保持目标模块 |
| LR | 5e-6 / 1e-5 / 2e-5 的小范围对照；先记录真实旧 LR |
| Optimizer | 新 AdamW 作为明确的增量 SFT 配置，记录重置；若研究完整断点续训，单独恢复 optimizer/scheduler |
| Epoch/Steps | 先1 epoch 或固定步数，保留中间 checkpoint；必要时扩至1–3 epochs |
| Batch/accum | 有效 batch 暂保持8（多卡时需核算实际值） |
| Grad clipping | max_grad_norm=1.0，记录 clipping 前后 |
| Context | 暂12K，仅训练合法可表达状态；按审计结果调整 |

LR 不应掩盖零步 Loss 异常。只有确认模型在初始前向正确、且训练更新后出现退化，才重点调查学习率、优化器状态和梯度冲突。

---

## 7. 阶段 D/E：实验矩阵及公平性

### 7.1 先做小规模受控训练

| ID | 数据 | 监督方式 | 要回答的问题 |
|---|---|---|---|
| E0 | 不训练 | — | canonical θ₀ 基线 |
| E1 | D_warm | 普通 SFT | 单纯旧数据续训的影响 |
| E2 | D_current + D_warm | 普通 SFT | 当前学生自然成功/拒绝采样基线 |
| E3 | D_repair + D_warm | Full-Splice，原 κ 权重 | 修复后复现原方法 |
| E4 | 与 E3 同一数据 | Full-Unweighted | κ 权重是否有益 |
| E5 | 与 E3 同一数据 | 仅对修复轨迹使用 Repair-Only（回放正常监督） | 纠错信号是否稀释 |
| E6 | 与 E3 同一数据 | Repair+Suffix | 失败前缀的影响 |
| E7 | D_repair + D_current + D_warm | 原 κ 权重 | 当前学生轨迹的价值 |
| E8 | 与 E7 同一数据 | 决定性动作增强 | 修复监督强度 |
| E9 | 累计训练数据 | fresh LoRA，从 base 重训 | 增量续训路径依赖 |

执行顺序：先 E0/E1/E2/E3/E4/E5；结合局部恢复、旧能力保持和实际 loss 结果决定是否开展 E6–E9。不要一次启动所有实验。若资源有限，优先 E0/E1/E3/E4/E5，并尽早补齐 E2 拒绝采样控制。

公平性要求：同一 canonical、H₀、任务集、预先固定的采样 seed、LR/优化器与评测协议；对齐或报告实际更新步数、监督 token 数、权重和、生成预算与 GPU 秒数。由于改变 loss mask 会天然改变监督 token 量，建议分成固定数据/步数的机制消融与固定有效 token/算力的预算消融，不要声称所有维度可同时严格匹配。

### 7.2 扩大 P1 与数据规模消融

当前18条干净修复记录中可能混有 dev_val；合法 train-only 数量需重新统计。18条足以做工程诊断，但不能作为稳定泛化的保证。

先覆盖当前 F0 的45个 train 失败任务；剩余候选可按场景、失败类型和停止原因分层。保留完整分母、无法修复记录、过滤原因，不要只统计成功子集。随后在固定 θ₀/H₀ 下进行多 rollout seed 的 train 采样，目标约50–100条多样化干净修复轨迹（资源允许时，非硬性门槛）。相同 task/scenario 的多条轨迹仍非独立任务，不能夸大有效数据规模。

规模消融可用8、16、32、64条唯一修复轨迹或实际可用规模；尽量采用嵌套子集、场景分层、多个抽样 seed。报告唯一 task/scenario、修复 turn、监督 token、档位分布与重复次数。相同轨迹重复3次增加暴露次数但不增加数据多样性。

### 7.3 正式 RQ1 的对照（方法文档 §7.1–7.6）

在冻结 H₀ 下，比较 L₀、固定 L₁/L₂/L₃/L₄、完整 MSH、整轨迹拒绝采样 SFT、教师直接改写/续写等核心对照；按相同可用状态、教师/环境预算与监督 token 口径报告。共同可修状态上的档位比较与总预算下的覆盖率比较分别呈现。正式实验至少3个训练种子，报告全部结果，而不是只选择最优 seed。

预算按原方案拆分：C_env（学生生成及环境步数）、C_teacher（教师生成及进入训练的 token）、C_score（logprob 前向计算）、C_train（训练步数/GPU 秒）。特别记录 locator 的高推理成本、重试与 replay 成本；不能忽略失败候选的搜索成本。

---

## 8. 阶段 D/E：评测统计、行为恢复与遗忘分析

### 8.1 当前 0.5333 vs 0.5000 如何解释

TGC 净差为1/30（-3.33个百分点）；SGC 净差为1/10场景（-10个百分点）。dev_sel 仅10个独立场景，单次结果不能确认真实退化，也不能以置信区间重叠就断言没有退化。需要逐任务配对信息。

设 b 为原失败→新成功的任务数，c 为原成功→新失败的任务数，则当前 c=b+1。可能是0新增、1退化；也可能是5新增、6退化；两者总分完全相同，但学习机制不同。

### 8.2 每轮必报的配对指标

```text
n11: θ0成功、θ1成功
n01: θ0失败、θ1成功
n10: θ0成功、θ1失败
n00: θ0失败、θ1失败
FRR = n01 / (n01+n00)  # Failure Recovery Rate，失败恢复率
SRR = n11 / (n11+n10)  # Success Retention Rate，成功保持率
ΔTGC = (n01-n10) / N
```

另报 TGC、SGC、停止原因、max_steps、伪造完成、平均生成长度/环境步数、API 执行错误等。针对已知修复类型，记录决定性状态动作 NLL、无帮助局部恢复率、独立续写成功率。区分训练任务上的拟合和留出任务上的泛化。

### 8.3 多种子与配对 bootstrap

- 工程阶段以固定样本的零步/短程检查为主，避免反复消耗 dev_sel。
- 初步候选：固定训练 seed，3个预先定义的 rollout seed；同一 task、seed、评测协议下配对 θ₀ 和 θ₁。
- 正式候选：至少3个训练 seed；每个 checkpoint 使用相同的一组 rollout seed。预先确定统计方法与晋升条件。
- 按 scenario 为抽样单位进行配对 bootstrap：每次有放回抽取场景，保留场景内所有任务和配对结果；先对固定场景的 rollout seed 汇总，或显式实施分层/多层重采样。训练 seed 的不确定性单独报告或纳入层次统计。
- 不能把30题×3 seed=90条 rollout 当成90个独立任务。只有10个场景时 bootstrap 本身也不稳定，应透明报告 CI、实际样本量和最小可检测效应（MDE）。
- 依原方法 §6.6，正式模型晋升要求 dev_sel 配对收益 CI 下界大于0；工程探索不要求每个变体都显著。若功效不足，应报告不确定性并按预先定义的协议处理，而不是事后放宽验收标准、挑选有利 seed 或启用 test 调参。
- 连续重复利用 dev_sel 选择配置会有适应性过拟合风险。限制候选数量、记录所有尝试；test 只在方法锁定后按正式协议报告。

---

## 9. MSH 的方法级风险与待验证研究假设

这部分属于科学问题，不能在工程问题尚未解决时直接当作根因，更不能为了得到正结果而悄悄改理论。

### 9.1 可修复性 ≠ 可学习性 ≠ 可泛化性

当前 MSH 定义（方法文档 §4.4）：κ_l(s)=KL(π_l^acc || π_θ)。它度量被接受的修复动作分布与原学生策略的距离。精确分布下，接受集合固定时：

```text
κ_l = log(1 / p_θ(A)) + KL(π_l^acc || π_0^acc)
κ_l >= κ_0
```

这一定义有价值，但低 κ 不等价于有限容量 LoRA 模型在共享参数下的高泛化收益。Pinsker 给出的是局部分布距离上界，不是训练后性能改善的充分条件；原方案 §4.5 的状态分布替换、逐状态近似与容量假设均有局限，应如实保留。

例：低 κ 的动作可能只修正一个任务特定 API 参数，中 κ 的动作可能教会一个能跨任务迁移的分页策略。距离、难度、覆盖、迁移价值之间不一定单调。当前 exp(-κ̄/Tw) 降权有可能压低最有价值的纠错信号，也可能减少有害的离策略行为；需要 E3/E4 及监督消融来判别。

从局部代理损失的一阶近似看，若 g_R=∇L_R 为目标能力代理梯度，g_c=∇L_c 为修复数据梯度，则小步更新后 ΔL_R≈-η g_R^T g_c。κ 并不直接保证梯度对齐。注意这里 L_R 是可微代理目标，不是 verifier 的离散成功率本身；不应把它当成真实任务收益的无条件预测器。

建议先验证 κ 与决定性动作 NLL 下降、无帮助恢复率、留出同类状态收益的关联，再考虑是否需要梯度对齐等扩展。若数据支持非单调区间，作为研究结果报告，而不是强行证明预设结论。

### 9.2 完整拼接监督可能强化失败前缀

单步干预后整条轨迹成功，不代表所有早期动作均合理。成功筛选也改变了后缀分布。原方法普通 token 权重1的设计可能保持学生风格，也可能强化低效/错误前缀；用第6.4节消融检验。

建议记录前缀中无效 API 调用、重复操作、异常与冗余步数；比较训练前后是否更常产生此类行为。不要用主观 LLM 判断直接剔除所有看似冗余动作，先区分真实错误、合理探索与必要上下文。

### 9.3 κ 的有限采样偏差与单位问题

原估计量（§4.4、§12.6）：

```text
κ_hat_l = mean_{accepted a}[log π_l(a|s) - log π_θ(a|s)]
          + log(m / number_of_accepted_actions)
```

精确 KL 的非负性和上界关系不自动传递给有限样本估计。m=1 时 L₀ 只要一次成功就得到 κ_hat_0=0；m=2 时接受数1或2，估计只可能 log2 或0。若动作150 token，log2/150≈0.00462。一次成功可能只是运气，不代表真实修复距离接近0。

另一个偏差来自 n 次续写判定：若 β=0.5，且实现为 Q_hat>=β，n=1 的接受概率为 q，n=2 为1-(1-q)^2。真实 q=0.2 时，接受概率可从0.2变成0.36；因此 m=n=2 观察到更高覆盖率，可能部分来自判定变化，而不仅是帮助变得更有效。

必须审计：

- 实际 β、比较符号、n、成功次数、候选动作数、重试和早停策略，是否符合文档。
- 区分 m（动作采样）和 n（续写验证），在少量代表状态上分别改变它们，避免混淆；用 m,n=4 或8进行校准，必要时独立重复验证关键动作。
- 接受集合计数是否按实际采样出现次数，而不是错误去重后仍使用原 m；多次相同动作的处理口径必须一致。
- logprob 是否来自相同模型、真实无帮助/有帮助状态和实际采样分布；若使用 temperature、top-k/top-p 等改变采样分布，明确是按原始策略还是采样后分布计算，不能无说明混用。
- L₄ 若采用确定教师动作，明确其点质量分布假设，对应 -log π_θ(a^T|s)；若教师随机产生多个候选，不能随意将未知教师 logprob 当成0并声称得到精确 KL。
- 序列级 κ、per-token κ̄、动作长度、依赖度项、稀有度项、接受数、独立续写成功率、raw NLL 都要保存；负估计值记录并调查，不静默伪造为精确非负 KL。训练权重仍按原式 max(κ̄,0) 处理。
- 确认 kappa_max=10 的单位与实际应用位置。截图中 per-token 值约0–1.19，若阈值10也是 per-token，且仅记录不拦截，则当前没有实际内化筛选作用；如果是序列级，不能直接与 per-token 对比。
- 按 token 归一化后，不能直接把 κ̄ 代入序列级 Pinsker 界；从接受集合选最大无帮助似然动作后，训练采样目标也不同于原 π_l^acc 的直接采样。区分精确理论量、估计量、选出的动作与训练权重。

对少量代表状态报告 κ 排序稳定性、L₀ 接受概率区间、不同档位的覆盖和成本，随后才进入阈值校准、簇级路由。对跨轮学习进度，不仅统计当前失败中被接受状态的 κ（容易受选择偏差影响），也尽量使用固定状态面板，并记录教学 harness 版本和未修复状态。

### 9.4 什么时候才允许进入外化和三方协同进化

当前先验证贡献1的内化链路；不要因为一次 Round1 无增益，就使用部署 harness 的收益掩盖模型学习问题。

正式进入 RQ2/RQ3 前，应具备：

- 工程链路无未解释异常，数据合规。
- 明确的局部可学习性证据及对旧能力影响的测量。
- 原始 MSH 和替代方法的公平对照，κ 的预测能力或局限已有初步校准。
- 可复现的模型晋升/回滚规则，或对无法晋升的原因有明确证据。
- 分流阈值有实验依据，且部署组件只使用部署合法信息。

如果原 MSH 在可靠实验中仍不能优于固定档位或普通拒绝采样，应遵循原方案 §7.6、§8 的 Go/No-Go 和退路，诚实报告负结果。原方法允许在模型候选未晋升时回滚 θ，再按预先定义规则研究部署 harness 更新；这与当前 pilot 为了隔离内化问题暂缓 F2/完整协同并不冲突，但不得把未通过的 Round1 当作正式模型升级。

---

## 10. 执行路线图与验收门槛

| 阶段 | 最优先动作 | 产出 | 进入下一阶段的条件 |
|---|---|---|---|
| A0 | 冻结资产、读取 Job 1969806、统一配置 | manifest、现有证据及差异表 | 基线与评测口径可重建 |
| A1 | D1–D8、损失及梯度测试 | 原生/加权 NLL、梯度差、代码修复及测试 | 无未解释 adapter/loss/accum 问题 |
| B | split、replay、splice、token mask 审计 | clean train-only 数据及审计台账 | 正式样本通过硬约束 |
| C | 4–8条 Repair-Only 过拟合 | NLL 和无帮助局部恢复曲线 | 验证或明确定位局部学习障碍 |
| D | 受控 Round1：E0–E5 优先 | 训练曲线、逐任务配对、FRR/SRR | 候选有明确机制证据，遵守正式晋升规则 |
| E | 扩大 train P1、κ 校准、正式 RQ1 | 规模消融、预算、CI、帮助策略对比 | 根据预设 Go/No-Go 判断是否推进 |
| F | 分流、外化、剪枝、教学 harness 进化 | 三方交叉评测、画像、J(θ,H₀)、交互项 I_t | 按原方案逐轮验收与回滚 |

优先不要做：更换8B/更大模型、提高 LoRA rank、无限重复现有18条、直接降低 verifier 标准、同时修改多个核心变量、使用 dev_val 训练、用 test 挑 checkpoint、为了分数正向跳过失败记录。

---

## 11. 要求 Agent 最终交付的文件与汇报格式

以下是建议新增的输出目录（实际项目结构可适当调整，并在报告中说明），不要覆盖原始方法文档或实验目录：

```text
runs/diagnostics/round1_audit_<run_id>/
  manifest.json
  job_1969806_summary.md
  root_cause_report.md
  adapter_equivalence.json
  loss_equivalence.json
  gradient_accumulation.json
  data_provenance.jsonl
  replay_mismatch_report.jsonl
  token_mask_audit.jsonl
  clean_train_repair_manifest.json
  experiments.jsonl
  paired_eval.jsonl
  next_actions.md
```

另提交代码 diff、回归测试、实际执行命令、运行日志路径和新 adapter/data 路径；对修复前后分别记录结果。尚未执行的文件不得伪装为实际产物，可在 `next_actions.md` 标记待办。

### 11.1 根因报告必须包含

| 字段 | 要求 |
|---|---|
| Issue ID / priority | 稳定编号与优先级 |
| Hypothesis | 问题假设 |
| Status | confirmed / suspected / ruled_out / not_tested |
| Evidence | 日志、代码行、样本ID、数值与复现命令 |
| Impact | 对 loss、数据合法性、P1、Round1、评测及后续科研结论的影响 |
| Fix | 精确说明改动，不把方法变体描述为 bug 修复 |
| Regression | 已执行测试、预期与实测结果 |
| Recompute | 哪些旧结果需作废/重跑，哪些可复用 |
| Remaining risk | 未解决问题、计算预算和下一步 |

### 11.2 向研究者汇报时必须回答的六个问题

1. Loss=4.001 到底是哪个原因？真实未加权 NLL、加权 NLL、日志值和等效 batch 梯度分别是多少？是否确认 adapter 初始化正确？
2. 当前混合数据中有多少唯一 train 修复任务、多少 dev_val、多少决定性动作实际被监督？各数据源有效 token 与权重占比是多少？
3. 从 canonical 继续训练是否可靠？短程正向控制能否学会修复动作？从 base 重训是否有必要？
4. Replay mismatch 的第一处状态分叉在哪里？哪些是表示差异，哪些是真实状态错误？有多少样本经过独立完整复验？
5. TGC/SGC 变化中有多少新增成功、多少旧能力退化？配对结果及多 seed 不确定性如何？
6. 数据不足、监督稀释、κ 权重不合理、失败前缀监督和模型容量等假设，哪些已经被实验证实，哪些仍待验证？下一轮最有信息量的实验是什么？

### 11.3 停止与阻塞汇报

若当前阶段无法通过，停在该阶段报告事实，不应通过盲目调参或扩大规模掩盖问题。报告已完成工作、未完成工作、真实失败原因、所需资源/授权、最小下一步。若存在数据污染或评测协议错误，明确影响范围，保留原始证据并重新生成合规实验结果。

---

## 12. 最终研究原则

本次 Round1 的下降只说明当前更新未获得观测到的净收益，并且存在待排查的训练 Loss 异常。它既不能证明 MSH 无效，也不能证明 MSH 已经有效。

最重要的是区分：

- **Repairability（可修复性）**：帮助能否使学生完成当前失败任务？
- **Learnability（可学习性）**：学生能否在去掉帮助后学会修复行为？
- **Generalizability（可泛化性）**：学到的行为能否迁移至未见任务，同时保持已有能力？

先证明训练系统可以正确学习，再证明 MSH 产生的修复数据比公平对照更有学习价值，最后验证修复距离能否成为模型与 harness 协同进化的可靠共同尺度。不要把预期结果当成真实实验结果。
