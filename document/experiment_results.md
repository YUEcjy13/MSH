# MSH 实验记录与结果

> 只记录正式实验；smoke、G0/G2 单条验证、被取消的 v2 不列入。每个实验固定记录：目的、数据、配置、结果、结论/问题、证据强度、产物路径。
> 方法理论见 `MSH_CoEvolution_Research_Proposal.md`；工程实现见 `full_framework_design.md`。

## 0. 公共设置

- benchmark：AppWorld 0.1.3.post1（data 0.1.0），按 scenario 划分。
- 学生：Qwen3-4B-Instruct-2507，LoRA r=16、alpha=32、dropout=0.05。
- 部署 harness：\(H_0\) simplified ReAct code agent，`max_steps=40`。
- 推理：vLLM，上下文 40,960；prompt budget 32,768，生成预算 3,000。
- 数据：
  - train 90 题 / 30 场景，参考解开放；
  - dev_val 27 / 9，参考解开放；
  - dev_sel 30 / 10，参考解关闭；
  - test_normal 168 / 56、test_challenge 417 / 139，最终才使用。
- 正式 SFT 只允许 train；dev_val 修复只用于教学/P1 统计，不进入 SFT。
- 训练 token 必须保留决定性动作 \(a^\star\)；不能用普通 head+tail 把中间动作切掉。

---

## E1 Warm-start：4B + 221 条 train 成功轨迹

**目的**：把 Qwen3-4B 从“不会 AppWorld”拉到“会一部分、失败为近失”，作为后续 MSH 的起点。

**数据**

- 采样模型：API 学生 `deepseek-v4-flash`（thinking disabled）；
- 环境：AppWorld train；\(H_0\)；
- 3 次采样，只保留成功轨迹；
- 221 条成功轨迹，覆盖 82 个唯一 train 任务；
- 文件：`data/sft/warmstart_train_combined3_plan.jsonl`；
- 保留规划文本，去掉 `<soapnote>`、`<think>` 标签；
- 训练上下文 12,288，head+tail：头部最多 4,096 token，尾部保留成功收尾。

**训练**

- 3 epochs；84 步；约 70 分钟；
- `train_loss≈0.533`（注意：当时 Trainer 存在 8× gradient accumulation 缩放 bug，详见 E6）；
- adapter：`runs/sft/warmstart_4b_clean_3ep_12k`。

**评测**

| split | TGC | SGC | 说明 |
|---|---:|---:|---|
| dev_sel 30 | 0.533（16/30） | 0.30 | 旧记录；当前同代码复测见 E8，单次波动很大 |

**结论**

- warm-start 可用，失败以 completed 近失为主；
- 旧 0.533 不能当作固定真值：同代码重跑 θ0 得到 0.433/0.567/0.567（seed100/101/102）。

**关键问题**

- 早期 8B base + 1 epoch + 8192 只测 3 题 0/3；根因是头部截断切掉 `complete_task`。改成 head+tail 后 4B 才有效。此 8B 试跑不再列入正式结果。

---

## E2 F0：正式失败集

**目的**：用 canonical warm-start 学生 + \(H_0\) 在完整 train/dev_val 上收集正式失败轨迹。

**配置**

- 学生：`runs/sft/warmstart_4b_clean_3ep_12k`；
- train 90 + dev_val 27；
- `max_steps=40`，seed=100，4 workers；
- prompt budget 32,768；生成 3,000；
- context manager 保留初始任务 + 最近 observation，中间截断加 `[Context note]`。

**结果**

| split | 成功/总数 | TGC | SGC | 停止原因 |
|---|---:|---:|---:|---|
| train | 45/90 | 0.500 | 0.200 | 82 completed，8 max_steps |
| dev_val | 15/27 | 0.5556 | 0.111 | 26 completed，1 max_steps |

- 0 个 context 错误；7 条轨迹触发 32K 截断；
- train 失败 45：37 completed 近失 + 8 max_steps；
- dev_val 失败 12：11 completed 近失 + 1 max_steps；
- 失败清单：`runs/full/failures/train.json`、`devval.json`；
- 轨迹：`runs/full/rollouts/{train,devval}_h0/`。

**结论**

- 学生稳定在 50–56% TGC，失败适合 MSH；
- context 策略有效，未再出现 400 context 错误。

---

## E3 P1：24 状态单步修复，\(m=n=1\)

**目的**：描述性统计单步可修复率、档位、\(\hat\kappa\)。

**数据**

- 从 F0 的 57 个失败中按场景分层选 24：16 train + 8 dev_val，每场景最多 1 个，优先 max_steps；
- 清单：`runs/full/p1/selected.json`；源轨迹：`runs/full/p1/src/`。

**配置**

- canonical warm-start adapter；\(H_0\)；
- 全阶梯 \(L_0\)–\(L_4\)；\(\beta=0.5\)；
- \(m=n=1\)；
- locator high reasoning effort，help low；
- locator max_tokens=48,000；
- `kappa_max=10`，只记录不拦截；
- 输出：`runs/full/p1/repairs/`。

**结果**

- 原始 **18/24 repaired（75%）**，6 multi_step；
- 排除 replay mismatch 后 **17/24（70.8%）**；
- 原始档位：\(L_0=9,L_1=1,L_2=1,L_4=7\)；
- 教师成本：locator 24 次，prompt 172k / completion 377k / reasoning 364k，约 4,354 秒；help 17 次，82k prompt / 5.6k completion，约 175 秒；
- 1 条 replay mismatch：`b119b1f_2`（`[46]`）。

**结论**

- 单步可修复率显著高于 30% 门槛；
- \(m=n=1\) 噪声明显，需 \(m=n=2\)。

---

## E4 P1：同 24 状态复核，\(m=n=2\)

**目的**：验证 75% 是否由单次采样偶然造成。

**配置**

- 同 E3 的 24 状态；
- \(m=n=2\)；其他同 E3；
- 输出：`runs/full/p1_m2/repairs/`；
- 运行约 5 小时 35 分。

**结果**

- 原始 **20/24 repaired（83.3%）**，4 multi_step；
- 干净 repaired（排除 replay mismatch）**18/24 = 75%**；
- 档位（干净）：\(L_0=10,L_2=5,L_4=3\)；
- replay mismatch：`68ee2c9_1`（\(L_0\)）、`6ea6792_1`（\(L_4\)）；
- 0 个 job error。

**结论**

- 75% 干净可修复率与 \(m=n=1\) 的 17/24 接近，不是一次偶然；
- \(m=n=2\) 把档位更多推向弱帮助，符合 MSH 预期；
- replay mismatch 是数据质量瓶颈。

---

## E5 迭代修复：6 个 multi_step

**目的**：检查单步失败状态能否通过多步修复。

**配置**

- 6 个 multi_step：`e3d6c94_2, cf6abd2_1, 6ea6792_1, 383cbac_1, afc0fce_1, 29caf6f_2`；
- `--iterative --max-fix 3`；
- 其余同 P1；输出：`runs/full/p1_iter/repairs/`；
- 运行约 2 小时 25 分。

**结果**

- 4 repaired、2 仍 multi_step；
- 干净仅 2 条：`cf6abd2_1`（\(L_1\)）、`383cbac_1`（\(L_4\)）；
- 另 2 条 success 但 replay mismatch：`6ea6792_1`、`29caf6f_2`；
- 去重后**没有新增干净状态**。

**结论**

- 迭代修复能修一部分，但当前数据质量瓶颈是 replay mismatch；
- 6 个 multi_step 不足以支撑正式迭代结论。

---

## E6 Round1 v1：full-splice，dev_val 污染，invalid

**目的**：初次把 MSH 修复数据与 warm-start 混合做 SFT。

**数据与配置**

- 275 条：warm-start 221 + 18 条干净修复 × repeat 3；
- **问题**：18 条干净修复中 7 条来自 dev_val；54 条 extra 记录中 21 条来自 dev_val；
- 从 canonical adapter 继续训练；
- 1 epoch、12,288、batch 1、grad accum 8、LR 1e-4、35 步；
- 输出：`runs/full/round1_sft/adapter`（已归档到 `runs/invalid_round1_devval_leak/`）。

**结果**

- `train_loss=4.001`；
- dev_sel 30：TGC **0.500（15/30）**，SGC 0.20；
- 旧 θ0 为 0.533。

**问题与结论**

1. **dev_val 污染**：违反 split 协议；round1 标记 `invalid_for_official_protocol`。
2. **8× loss/梯度缩放**：Qwen3 forward 含 `**kwargs`，Trainer 认为模型接受 `num_items_in_batch`，不再按 grad accumulation 除 loss；`WeightedTrainer` 未归一化，导致 loss/梯度约 8×。4.001 ≈ 8×0.5。
3. **head+tail 切掉 a\***：至少 4 条修复动作在训练 token 外；SFT 实际没学到修复动作。

**修复**

- `select_clean_repairs` / `build_round1_sft` 增加 train-only 硬过滤；
- `WeightedTrainer` 设 `model_accepts_loss_kwargs=False`；
- 新增 Repair-Only / Repair+Suffix 构造，保证 a* 进入训练 token。

---

## E7 Round1 v3：train-only + Repair-Only

**目的**：在修正数据污染、动作截断、8× 缩放后，第一次受控内化实验。

**数据**

- `data/full/round1_repair_only_mix.jsonl`；
- 260 条：warm-start 221 + 13 条唯一 train-only 干净修复 × repeat 3；
- 13 条档位：\(L_0=7,L_1=1,L_2=4,L_4=1\)；
- Repair-Only：保留合法前缀作为上下文，只监督 a*，动作放在序列末尾；
- 权重：a* 为 \(\exp(-\hat\kappa/T_w)\)，\(T_w=1\)；其他 token 权重 1。

**训练**

- 从 canonical adapter 继续；
- 1 epoch、12,288、batch 1、grad accum 8、LR 1e-4；
- 修正后的 `train_loss=0.458`；
- adapter：`runs/full/round1_v3_sft/adapter`。

**评测：dev_sel 30，3 个 rollout seed**

| seed | θ0 | v3 | delta |
|---|---:|---:|---:|
| 100 | 13/30 (0.433) | 18/30 (0.600) | +5 |
| 101 | 17/30 (0.567) | 17/30 (0.567) | 0 |
| 102 | 17/30 (0.567) | 14/30 (0.467) | -3 |
| 合并 | 47/90 (0.522) | 49/90 (0.544) | **+2** |

- 合并 90 个配对任务：均值 +0.022，95% CI **[-0.089, 0.144]**；
- seed100 配对：n11=10、n10=3、n01=8、n00=9；FRR=0.471、SRR=0.769；
- seed101 无变化；seed102 退化。

**结论**

- 修复工程问题后，v3 在 seed100 有明显正信号，但跨 seed 不稳定；
- **当前证据不足以宣称 MSH 已有效**；
- 最可能瓶颈：train-only 干净修复只有 13 条，且 7 条是 L0、L4 只有 1 条。

**重要口径修正（2026-12-16 后审计）**

- v3/v4 训练时 `weighted_causal_lm_loss` 仍按权重和归一化；Repair-Only 样本内 a* 权重相同，κ 权重会被约掉。因此 E7/E8 实际主要比较的是“Repair-Only vs Repair+Suffix”，不是有效 κ 加权。
- 已改为按监督 token 数归一化（`sum(w*CE)/count(valid labels)`），使 κ 权重真正缩放样本贡献；v5 将首次使用修正后的加权目标。
- E7/E8 的正负结果仍可用于监督范围比较，但不能用于证明或否定 κ 加权本身。

---

## E8 Round1 v4：train-only + Repair+Suffix

**目的**：验证保留成功后缀是否比 Repair-Only 更好。

**数据与配置**

- `data/full/round1_repair_suffix_mix.jsonl`；
- 221 warm-start + 13 条 train-only 干净修复 × repeat 3 = 260；
- 保留短前缀、a*、成功后缀；a* 和 suffix 都监督；
- 从 canonical adapter 继续；1 epoch/12k/grad accum 8；
- `train_loss=0.486`；
- adapter：`runs/full/round1_v4_sft/adapter`。

**结果**

- dev_sel 30：TGC **0.433（13/30）**，SGC 0.10；
- 与同代码 θ0 (0.433) 持平，低于 v3 的 0.600；
- v4 vs v3 配对：n11=9、n10=9、n01=4、n00=8，净 **-5**。

**结论**

- Repair+Suffix 没有帮助，反而稀释决定性动作监督；
- 当前主线保留 Repair-Only；后缀不是瓶颈。

---

## E9 固定状态局部 NLL 探测（2026-12-16）

**目的**：不依赖 TGC，直接检查不同 adapter 是否学会决定性动作 a*。

**配置**

- 数据：`data/full/round1_repair_only_mix.jsonl` 中的 13 条唯一修复记录；
- 输入/标签：Repair-Only；只计算 a* 监督 token 的 NLL；
- 模型：Qwen3-4B-Instruct-2507 + 各 adapter；bf16；H100；无 dropout；
- 输出：`runs/full/probe_repair_nll.json`。

**结果（平均 a* NLL / token）**

| adapter | NLL |
|---|---:|
| canonical | 0.872 |
| v3 Repair-Only | **0.392** |
| v4 Repair+Suffix | 0.483 |

**结论**

- v3 明显降低了 a* 的 NLL，说明它确实学会了修复动作；
- v4 也下降，但弱于 v3，与 v4 的 TGC 更低一致；
- v3 的整任务 TGC 不稳定，不能解释为“完全没学到”，更可能是动作学习未稳定迁移到完整任务，或评测样本太小；
- 下一步 v5 应在扩大 train-only 修复数据后继续用该 probe 检查 a* NLL，并结合 TGC 判断迁移。

---

## E10 P1b 扩数据 + v5（2026-12-16 完成；v5 未显示稳定增益）

**目的**：把 train-only 干净修复从 13 条扩到约 25–30 条，验证 MSH 是否能稳定增益。

**数据/配置**

- 从 F0 剩余 train 失败中分层选 17 个新状态（每场景 1 个）；
- 清单：`runs/full/p1b/selected.json`；源：`runs/full/p1b/src/`；
- P1b：\(m=n=2\)，locator high/help low，`kappa_max=10`，6 小时；
- 输出：`runs/full/p1b/repairs/`；
- v5 数据：合并 p1/p1_m2/p1_iter/p1b 的 train-only 干净修复，Repair-Only，repeat 3 + 221 warm-start；
- v5 SFT：从 canonical adapter 继续，修正 Trainer scaling；dev_sel 30 评测。

**P1b 结果（1971456，已完成）**

- 17 个状态：`repaired=12`、`multi_step=4`、`error=1`；
- 12 条 repaired 的档位：`L0=8`、`L1=1`、`L2=2`、`L4=1`；
- `replay_success=true` 但 `replay_mismatch` 非空的 3 条：
  `76f2c72_1`、`b0a8eae_2`、`ccb4494_2`；
- `select_clean_repairs` 会把这 3 条排除，**不得进入 SFT**；
- P1b 进入 v5 的干净修复为 9 条；与 p1/p1_m2/p1_iter 合并后共 22 条唯一干净修复。

**v5 数据**

- `data/full/round1_v5_mix.jsonl`；
- 选择：`kept=22`，`skipped_status=17`，`skipped_replay=8`，`skipped_split=14`，`duplicates=10`；
- warm-start 221 条，repair 22 条 × repeat 3 = 66 条，总计 287 条；
- 只允许 train split；Repair-Only；\(T_w=1.0\)。

**v5 任务状态**

- 第一次 v5 SFT `1971457` 在 `h004` 启动 1 秒即失败：
  `ModuleNotFoundError: No module named 'msh'`。根因是 Slurm 脚本用
  `python scripts/build_round1_sft.py` 直接执行，`sys.path[0]` 是 `scripts/`，
  没有把 `project/msh` 加入模块路径；v3/v4 不跑 build 脚本所以没有暴露。
- 已在 CPU 侧用 `PYTHONPATH=project/msh` 重建 v5 数据并验证成功；
- 已修复 `scripts/round1_v5_sft.slurm`：加入 `export PYTHONPATH="$MSH/project/msh"`；
- 重新提交 v5 SFT **1972336**（gpuB，1 GPU）：8 分 32 秒完成，`train_loss=0.4440`，adapter 已保存；
- 第一次评测 **1972337** 只跑了 3/30 题：`g1_eval.slurm` 默认 `EVAL_N=3`，`select_ids(..., per_scenario=0)` 取前 3 题；该结果 `tgc_loaded=1/3`，**不能作为 dev_sel 正式结果**；
- 已把 `g1_eval.slurm` 默认改为 `EVAL_N=30`，并提交完整评测 **1972426**（gpu-A6000，2 workers，seed=100，同一输出目录补跑剩余 27 题）。

**v5 完整 dev_sel 结果（1972426，30/30）**

| 实验 | TGC | SGC | 成功/30 | 说明 |
|---|---:|---:|---:|---|
| θ0 baseline | 0.433 | 0.100 | 13 | 同代码、同 seed |
| v4 Repair+Suffix | 0.433 | 0.100 | 13 | |
| **v5 κ 加权 + 扩数据** | **0.467** | **0.300** | **14** | |
| v3 Repair-Only | 0.600 | 0.300 | 18 | 同一 30 题、同 seed 的 pilot 对照 |

注：v3 的 0.600 来自 `round1_v3_eval_dev_sel` 同一 30 题、同 seed 配置；v5 与其逐题配对比较为 **−4/30（−13.3 pp）**，场景 bootstrap 95% CI **[-36.7, +10.0] pp**，跨零。v5 相对 θ0 为 **+1/30（+3.3 pp）**，CI **[-20.0, +26.7] pp**，同样跨零。

评测 seed 波动很大，不能只看 seed100：

| 实验 | seed100 | seed101 | seed102 | 合并成功/90 |
|---|---:|---:|---:|---:|
| θ0 | 13/30 | 17/30 | 17/30 | 47/90 = 0.522 |
| v3 | 18/30 | 17/30 | 14/30 | 49/90 = 0.544 |
| v5 | 14/30 | 14/30 | 14/30 | 42/90 = 0.467 |
| **lr5e5** | **17/30** | **16/30** | **21/30** | **54/90 = 0.600** |

三 seed 场景 bootstrap（每个任务先在三个 seed 上取平均，再按 scenario 重采样）：

```text
v5 − v3    = −7.8 pp，95% CI [-16.7, +1.1] pp
v5 − θ0    = −5.6 pp，95% CI [-17.8, +7.8] pp
v3 − θ0    = +2.2 pp，95% CI [-8.9, +13.3] pp
```

v5 在三个 seed 上都是 14/30，没有一次追平 v3 或 θ0；v5 相对 v3 的区间上界只有 +1.1 pp，证据方向明确偏负。v3 相对 θ0 仍是弱正向，但区间跨零。

三 seed 的 SGC 均值：θ0 0.200、v3 0.300、v5 0.233；v5 也没有表现出 SGC 优势。

**固定状态 a* NLL probe（1972428）**

13 条 train-only 修复状态，Repair-Only 输入，只计算 a* 的 token NLL：

| adapter | 平均 NLL/token | 中位 NLL/token |
|---|---:|---:|
| base | 0.8717 | 0.9447 |
| v3 | 0.3917 | 0.4065 |
| **v5** | **0.3876** | **0.3744** |

逐任务看，v5 相对 v3：8 条更低、5 条更高；最大改善 `34d9492_1`（−0.269），最大退化 `2a163ab_1`（+0.233）。平均只差 −0.004，局部动作学习与 v3 基本同一水平。

**结论**

- v5 三个 seed 全部 14/30，稳定低于 v3（49/90）和 θ0（47/90），没有一次追平；相对 v3 的三 seed bootstrap 上界只有 +1.1 pp；
- 修正后的 Trainer scaling 正常（`train_loss=0.444`），且 a* NLL 与 v3 基本持平，说明 v5 并不是“没学会决定性动作”；
- 局部动作学习没有转化为完整任务收益，和 v5 端到端退化、v3 仍是最好 pilot 的结果一致；当前更像“局部拟合/能力遗忘”，而不是动作信号完全无效；
- v3 相对 θ0 是 +2.2 pp、CI 跨零，只能算弱正向，不能作为显著有效结论；
- 不支持“MSH 已初步有效”的结论；下一轮必须做受控消融，区分 κ 加权、数据规模和遗忘。

**状态**

- P1b 已完成；v5 SFT 已完成；v5 完整 dev_sel 已完成；a* probe 已完成；
- 证据文件：`runs/full/probe_repair_nll_v5.json`、`runs/full/compare_v5_v3.json`、`runs/full/compare_v5_theta0.json`。

**后续实验（进行中）**

- `1972776`：同一 v5 数据、同一 canonical 初始化，`lr=5e-5` 的保守 SFT，已完成；`train_loss=0.4477`（v5 原为 0.4440），adapter 在 `runs/full/round1_v5_lr5e5_sft/adapter`；
- `1972777` seed100 已完成：**17/30、TGC 0.567、SGC 0.300**；相对 v5 的 14/30 是 +3，相对 θ0 seed100 的 13/30 是 +4，接近 v3 seed100 的 18/30。
- `1972778` seed101 已完成：**16/30、TGC 0.533、SGC 0.200**；相对 v3 seed101 的 17/30 是 −1，相对 θ0 seed101 的 17/30 是 −1。
- `1972779` seed102 已完成：**21/30、TGC 0.700、SGC 0.400**；相对 v3 seed102 的 14/30 是 +7，相对 θ0 的 17/30 是 +4。
- 三 seed 汇总：lr5e5 **54/90 = 0.600**，v3 49/90 = 0.544，θ0 47/90 = 0.522，v5 42/90 = 0.467；SGC 均值 lr5e5 0.300、v3 0.300、θ0 0.200。
- 三 seed 场景 bootstrap：lr5e5−v3 = **+5.6 pp，95% CI [-10.0, +20.0]**；lr5e5−θ0 = **+7.8 pp，CI [-7.8, +24.4]**；lr5e5−v5 = **+13.3 pp，CI [-0.0, +28.9]**。方向均偏正但全部跨零。
- 结论：保守学习率明显挽回了 v5 的端到端退化，且均值高于 v3/θ0；但样本只有 30 题×3 seed，CI 宽，不能称为已验证有效。这个结果支持“更新强度/遗忘是 v5 的主要问题”这一解释，值得继续做完整 round 和更大规模验证。
- P1b H 侧预检（CPU）：4 个簇全部路由 internalize，externalize candidates=0；因此完整 round 的部署 H 更新应记录为 no-op，不能为了“三方都有更新”而降低 n_min 或硬造组件。
- `1972802`：一轮完整闭环 pilot，canonical θ0、6 个 train 状态（m=n=2）、9 个 dev_val 场景、10 个 dev_sel 场景；执行 diagnose → externalization proposal/audit（n_min=3）→ SFT → teaching G 更新 → 2×2。该轮是 **pipeline pilot**，不是有效性结论。
- gpuB 无教师网络，但 v5 的 SFT/评测不需要教师 API。

---

## 附：已排除的工程环境问题

- F0 首次 context overflow：`apply_chat_template(tokenize=True)` 返回 `BatchEncoding`，原 `len(ids)` 只数到 2 个 key；已修，32K 截断真正生效。
- gpuB 教师网络：DNS 解析失败、Ark IP 443 不可达；教师修复必须走 A6000/L20。
- v4 首次评测 OOM：主机内存 OOM，不是 GPU OOM；2 workers 续跑完成。

---

## E11 完整闭环 pipeline pilot（2026-12-17）

**目的**：不是证明 MSH 有效，而是验证“诊断 → 分流 → 模型更新 → 部署 H → 教学 G → 2×2 → 接受/拒绝/回滚”在真实 GPU/教师/AppWorld 上能完整执行，并暴露接口问题。

**配置**

- θ0：canonical `runs/sft/warmstart_4b_clean_3ep_12k`；
- train：6 个 train 状态（`229360a_2, 29caf6f_1, 60d0b5b_1, 6104387_3, 76f2c72_1, aa8502b_1`）；
- P1：m=n=2；dev_val：9 个场景；dev_sel：10 个场景；
- H externalization：`n_min=3`；
- G：旧版评测 m=n=1（为规避共享教师账号 429），max proposals=3；
- 2×2：theta0/theta1 × H0（H 无外化组件）。

**结果**

| 步骤 | 结果 |
|---|---|
| diagnosis | 6 rollouts，3 failures；2 个簇：`unlocated` n=2 route=defer，`wrong_action` n=1 route=internalize |
| H update | externalize candidates=0；H 保持 H0（no-op） |
| model update | 1 条内化修复；`train_loss=0.4567`；theta1 adapter 生成 |
| dev_val | 9 题，TGC 0.444，5 failures |
| teaching G | old/new coverage 0.6/0.6，kappa 0/0；3 proposals 全部拒绝（CI 下界不正），G 保持 version 0 |
| 2×2 | theta0/H0 = 5/10 TGC 0.500；theta1/H0 = 6/10 TGC 0.600；+1 题 |

**工程问题**

1. `sbatch --export=ALL,TASK_IDS=a,b,c` 把逗号当导出分隔符，pilot 首次只运行 1 个任务；改为 shell `export` 后 `--export=ALL`。
2. `round_teach.py` 的 `repair_factory` 返回 `Repairer` 对象，而 `TeachingEvaluationBackend` 按 callable 调用；改为返回 `lambda traj: repairer.repair(traj)`。
3. 教师 API 出现 account-level 429；降低 `m=n=1`、workers=1，并把 `ChatModel` 重试改为 10 次、5→60s 指数 backoff；教学继续完成。
4. teaching 后的 2×2 在同一个 job 内未启动，拆成独立 `eval_matrix` 作业完成。

**结论**

- 闭环链路可以真实执行，接受/拒绝/回滚和 no-op H 都能落盘；
- 但这只是 6/9/10 的 pipeline pilot，模型只增加了 1 条修复，H 没有外化组件，G 没有接受 proposal；
- 2×2 的 +1/10 不能作为 MSH 有效性证据；
- 下一步应扩大 train 状态、使用 lr5e5 作为候选 θ，并在更多 dev_sel 场景上执行正式 round。

---

## E12 B2 线（AppWorld 0.2.0.dev0 + 自建扩展）前置校准

> **不是有效性结果。** 本节目的是确认 B2 数据、θ0 基线和全阶梯修复成本，给正式 S2/S3 定预算；主对比尚未开始。

**数据与模型**

- B2 共 30 族 × 6 = 180 条扩展任务；按角色拆为 ext_train 84、ext_dev_val 36、ext_dev_sel 54、transfer_eval 6。
- 正式 train：官方 90 + 扩展 84 = 174；dev_val 63；dev_sel 84（拆为 dev_sel_ext 54 / dev_sel_official 30）。
- θ0：base Qwen3-4B-Instruct-2507 在 train 174 条上 5 个 rollout seed 得到 175 条成功轨迹，LoRA-SFT 3 epoch，`train_loss≈0.143`；adapter `runs/b2/warmstart_adapter_3seed`。

**θ0 基线**

| 面板 | 配置 | 结果 |
|---|---|---|
| dev_sel_ext 54 | k=8，workers=3 | **54/54，infra_errors=0，TGC 39.12%** |
| train 174 × 3 seeds | θ0 rollout | 522/522，infra_errors=0，TGC 28.35%；稳定失败（≥2/3）124 条 |

- 39.12% 高于协议 S1 的 15–35% 目标。配对实验（同初始化 MSH vs warm-only）仍有效，但绝对数需注明这一偏差；是否降低 warm-start 强度重跑 θ0，待外部协议确认。

**S2 全阶梯成本校准**

- 作业 `1984865`（gpu-L20，1 卡）COMPLETED，2h13m54s，4 个状态，约 **33.5 min/状态**。
- 结果：3 个 repaired（选档 L3/L2/L0），1 个 multi_step；`n_repair_errors=0`。
- 教师：19 次调用，prompt 51.5k / completion 48.1k / reasoning 44.3k tokens，教师墙钟 389s；教师不是瓶颈。
- 所有被接受档的 `spliced` 都落盘且 `verify.replay_success=True`；未接受档没有 `spliced` 是正常现象。
- 外推：32 状态约 17.9 GPU·h，48 状态约 26.8 GPU·h；按协议最小规模选 **32**。正式 S2 已按 16+16 分片提交（`1985283` gpu-L20 / `1985289` gpu-A6000）。
- 32 面板预检：32/32 参考解非空，32/32 在 `load_split_map` 中均为 `train`，避免构建臂时静默丢样本。

**代码问题（已修/已报）**

- `round_diagnose` 默认没有逐状态 checkpoint；正式脚本已设 `MSH_REPAIRS_PARTIAL`。
- `select_panel` 把 official 当单一 stratum，32 面板原始只选 4 个 official；当前手工固定 16 official + 16 extension，代码级修法待外部确认。
- `probe_repair_nll.py` 的 `rows[221:]` 硬编码已改为 `meta.repair_only` 过滤，并支持 held-out `--task-ids`。

---

## E13 B2 Stage 3：MSH vs warm_only vs 固定 L4（正式主实验）

**目的**：在 B2 扩展面板上检验 MSH 选档数据是否比 warm-only 多训、以及固定 L4 教师动作更强。

**数据与配置**

- S2 合并面板：32 个候选失败状态，fresh rollout 实际失败 22 个；17 repaired、5 multi_step。
- 修复数据只取 `status=repaired` 且 replay-clean 的档位；`msh` 17 条（L0=2、L1=1、L2=5、L3=1、L4=8），`L4` 17 条，`warm_only` 0 条修复。
- 等监督预算 target=915289 字符（整条 warm-start 补齐，实际 915289–923360）。
- 训练：从 θ0 继续 LoRA-SFT，lr=5e-5、1 epoch、batch 1 / grad-accum 8、max_length=12288；三个训练种子 100/101/102。
- 评测：dev_sel_ext 54 题 × k=8，scenario/family 聚类 bootstrap（9 clusters），0 infra error。
- 主对比：`msh − warm_only`，单侧 α=0.05；`L4 − warm_only` 为固定档对照。

**逐 seed 结果（TGC）**

| seed | MSH | warm_only | L4 | MSH−warm（95% CI） | L4−warm（95% CI） |
|---|---:|---:|---:|---|---|
| 100 | 38.89 | 37.96 | 39.35 | +0.93pp [−1.85,+3.94] | +1.39pp [−1.62,+4.86] |
| 101 | 39.12 | 37.50 | 34.95 | +1.62pp [−2.78,+5.79] | −2.55pp [−4.40,−0.69] |
| 102 | 37.27 | 40.05 | 38.89 | −2.78pp [−6.25,+0.46] | −1.16pp [−4.17,+2.08] |

**三 seed 按任务平均后的 pooled 结果**

| 对比 | 均值差 | 95% CI | 单侧 p |
|---|---:|---|---:|
| MSH − warm_only | **−0.08pp** | [−1.54, +1.62] | 0.553 |
| L4 − warm_only | **−0.77pp** | [−2.62, +0.62] | 0.804 |

- 三 seed 点估计方向不一致；pooled CI 全部跨零。
- seed101 的 L4 vs warm CI 下界为负，但 seed100/102 不显著；不能据此宣称固定 L4 更好或更差。

**结论**

- 在 17 条修复数据、当前 32 状态面板、当前训练配方下，**没有检测到 MSH 相对 warm-only 的正效应**；预注册主对比未通过 Go/No-Go。
- 不能据此宣称 MSH 无效：有效修复数据量很小（17 条），档位覆盖稀疏，且部分任务 fresh rollout 直接通过，实际面板只有 22 个失败。
- 按协议 §5.5，当前不应直接进入 S4；可选路径是扩面板/提高 k 后重跑，或把论文改成条件结论。等待外部审查模型决定。
- 产物：`project/msh/runs/b2/s3/eval_s{100,101,102}/matrix.json`、`runs/b2/s3/aggregate_msh_warm.json`、`runs/b2/s3/aggregate_L4_warm.json`。

**S2 κ 可靠性（12 状态 × 2 组种子）**

- seed301（`1985294`）8h09m：8 个实际失败、4 repaired + 4 multi_step。
- seed302（`1989551`）6h02m：11 个实际失败、7 repaired + 4 multi_step。
- 两组共同状态 4 个、8 个 (task,level) 测量：Pearson **0.896**、Spearman **0.881**、相邻档符号一致率 **0.8**（5 pair）、argmin 选档一致率 **1/3**。
- 符号一致率超过协议 0.7，但共同状态仅 4 个、argmin 一致性低；可靠性只能算“弱支持”，不能据此把 κ 选档当成稳定信号。

---

## E14 P0 诊断：a* NLL 与面板内评测（外部 009bb9f 指示）

> E13 的空结果不能直接解释为 MSH 无效。外部模型指出三个缺陷：修复信号只占监督预算约 0.9%、dev_sel_ext 与 train 零族重叠、MDE 约 3.6pp；因此先做零新增修复的 P0 诊断。

**P0-2：a* token NLL（17 个 repaired 状态，seed100）**

| adapter | 平均 NLL/token |
|---|---:|
| θ0 | 0.7608 |
| warm_only | 0.7650 |
| MSH | **0.6662** |
| L4 | 0.6780 |

- MSH−warm = −0.0988，族聚类 95% CI [−0.1569,−0.0589]；**17/17 个状态下降**，动作确实被学进了模型。
- 这与 S3 任务成功率无变化形成对照：瓶颈可能在 a* 之后的续写或任务完成，而不是动作本身。

**P0-1：32 面板内评测**

- 任务 `1994720`（msh_s100 + warm_s100）和 `1994721`（θ0 + L4_s100），32 面板 × k=8，全部 4 个 cell 完成，0 infra error。

| arm | 32 面板 TGC | 22 失败子集 | 10 通过子集 |
|---|---:|---:|---:|
| θ0 | 16.41 | 8.52 | 33.75 |
| warm_only | 17.19 | 11.36 | 30.00 |
| MSH | 19.14 | 10.80 | 37.50 |
| L4 | 19.53 | 11.36 | 37.50 |

- 主对比 MSH−warm：22 失败子集 **−0.57pp**，95% CI [−5.43,+3.65]；32 面板 +1.95pp，CI [−3.45,+7.26]；10 通过子集 +7.5pp，CI [−5.0,+21.25]。
- L4−warm：失败子集 0pp，通过子集 +7.5pp；L4 与 MSH 没有差异。
- **结论**：a* 的 NLL 显著下降（17/17），但面板内失败状态的任务完成率没有提高；瓶颈在 a* 之后的续写/任务完成，或修复数据的剂量仍不足。按外部决策树，这属于“面板≈、NLL↓”分支，下一步应由外部模型决定是否做 P1 剂量扫描或检查续写。

**P0-3：贪心解码面板（temperature=0，k=1）**

| 子集 | n | θ0 | warm | MSH | L4 |
|---|---:|---:|---:|---:|---:|
| 32 面板 | 32 | 15.62 | 18.75 | 18.75 | 15.62 |
| 17 个受训状态 | 17 | 11.76 | 17.65 | 5.88 | 11.76 |
| 15 个无修复数据 | 15 | 20.00 | 20.00 | 33.33 | 20.00 |

- 17 个受训状态：MSH−warm = **−11.76pp**，bootstrap CI [−29.41,0]，0 wins / 2 losses。贪心解码并没有救回 MSH，反而在这 17 个状态上更低。
- 32 面板总体 MSH−warm = 0；15 个无修复数据状态的 +13.3pp 与修复数据无关，不能作为 MSH 效应。

**P0-4：逐档 θ0 序列对数概率**

- 33 个 replay-clean 档（17 个受训状态）中，θ0 总 NLL ≤25 的只有 **6** 个；训练后可发出概率 `p_emit≥0.2` 的只有 **1** 个。
- 17 个状态里 8 个 L4 档的 θ0 总 NLL 为 314–812，`p_emit` 为 0 到 10⁻¹²⁷ 量级；这些状态没有更低 κ 的 clean 档可替换（`lower_or_equal_05` 为空）。
- 逐档表：`runs/b2/s3/per_level_ell_table.json`；Q/κ/k* 回填：`runs/b2/s3/p0_answers.json`。

**当前判断（仅记录，不作后续决策）**

- 贪心与采样都不支持“MSH 的修复数据带来任务完成增益”；受训 17 状态上 MSH 反而低于 warm。
- 机制解释需要外部模型结合逐档 ell 与 Q 数据判断：可能是动作长度/序列概率、续写、或 replay 质量。按指示不启动 P1/S4。

## E15 P0′ 纯前向诊断（外部 22cdf32 指示）

- C：在 a* 前插入 `<RETHINK>` 标记；17 个状态 mean NLL 273.2→280.9（Δ=+7.8，3 wins/14 losses），标记没有降低 NLL。
- B：7 个有 help_text 的状态，a_fail 的 NLL 加 help 后平均 +25.4（0/7 下降；3 个变化 +50~+72，4 个不变）。反馈信号没有让失败动作更接近正确动作。
- D：a* 与 a_fail 的 NLL 差平均 446 nats（16/17 a* 更低），说明 a* 本身比失败动作更接近学生分布，但 DPO 的 chosen/rejected 仍有 86% token 重合，需要外部模型判断其梯度价值。
- 产物：`runs/b2/s3/p0prime_forward_theta0.json`。

## E16 P1′ lr 扫描（action-only，1 seed）

- 数据：`runs/b2/arms_action_only/msh/mix.jsonl`，17 条 repair-only 记录只监督代码块 + 175 条 warm-start；8 passes、seed100、LoRA r16 α32。
- 指标：17 个受训状态的 a* NLL、argmax 命中率；训练后 `p_emit≥0.2` 的档位数。

| adapter | mean NLL/token | argmax 命中率 | p_emit≥0.2 |
|---|---:|---:|---:|
| θ0 | 0.9667 | 83.4% | 0 |
| lr 3e-6 | 0.9124 | 84.2% | 0 |
| lr 1e-5 | 0.8708 | 84.4% | 0 |
| lr 3e-5 | 0.7828 | 85.1% | 0 |
| lr 1e-4 | **0.7011** | **86.1%** | 0 |

- 动作级指标随 lr 单调改善，说明 action-only + 更高 lr 确实在把 a* 写进模型；但 `p_emit≥0.2` 仍为 0，且未测任务成功率（机制指标优先，外部明确要求）。
- 产物：`runs/b2/s3/lr_scan/action_metrics.json`。

**外化首轮**：两个候选 cardinality/trigger 正常后被 regression 拒绝（premature −0.89pp，13 regressions；endpoint 0.0，14 regressions），H1 为空。

## E17 外化：修噪声门后的机制/安全门

- 机制门（22 个面板失败状态，k=4）：两个候选均 +2.27pp（4 improvements / 2 regressions），CI [−3.41,+7.61]；RecoveryHook 触发 14–32 次/22-task seed，组件确实触发。
- 安全门（dev_sel 84，k=4，`--min-regression-delta 0.5 --harm-tolerance 0.02`）：
  - premature：+0.60pp，CI [−2.67,+3.89]，1 个 >0.5 退化；被 `harm_ci` 拒绝。
  - **endpoint：+1.49pp，CI [−1.79,+5.67]，0 个 >0.5 退化；accepted**；H1 含 `ext-wrong_endpoint_or_param-prompt_rule-r0`，触发 52–70 次/84-seed。
- 关键修复：`component_accept` 之前让候选 harness 复用 H0 id，`RolloutBackend` 直接重载 base rollout，导致假的 0 增益；已改为唯一 harness id，并保存 rollout 以报告触发率。
- H1 的 32 面板 H0/H1 k=4 评测 `2017029` 已提交。

**H1 的 32 面板 H0/H1（k=4）**

| harness | TGC | n | infra | 触发/32-task seed |
|---|---:|---:|---:|---:|
| H0 | 18.75 | 32 | 0 | 0 |
| H1（endpoint prompt_rule） | **13.28** | 32 | 0 | 21–33 |

- H0−H1 = +5.47pp，bootstrap CI [−1.67,+12.5]；点估计上 H1 在面板上**有害**，且触发率很高。
- 安全门（dev_sel 84）接受、机制门（22 状态）方向为正，但 32 面板外部效度为负；外化接受规则仍不能直接用于部署决策，需要外部模型解释/改门。

**触发器特异性审计（零 GPU）**

| 候选 | pattern | fail 命中 | success 命中 | lift | 结论 |
|---|---|---:|---:|---:|---|
| premature（原始） | `Execution successful` | 9.99% | 11.94% | 0.84 | 拒绝 |
| endpoint（原始） | `Unexpected parameter...` | 5.84% | 3.89% | 1.50 | 拒绝 |
| premature（窄化重合成） | `successful|Execution` | 49.74% | 42.22% | 1.18 | 拒绝 |
| endpoint（窄化重合成） | 精确 `Unexpected parameter...` pattern | 5.84% | 3.89% | 1.50 | 拒绝 |

- 判据：`fire_rate_success ≤ 0.10` 且 `lift ≥ 2.0`。两轮候选都未通过；premature 的可观测失败签名与成功轨迹不可区分，endpoint 的精确错误 pattern 仍然不够特异。
- 这解释了 H1 在 32 面板上的负效应；按外部 P3，需要结构化触发（失败签名/复合条件），不再放宽门。

**recurrence endpoint 的四门结果**

- 触发器审计：after=2 成功侧 0.56%、lift 2.25，通过。
- 机制门（22 状态，k=4）：**accepted**，+2.27pp，CI [0,+5.95]，2 improvements、0 regressions。
- 安全门（dev_sel 84，k=4）：**harm_ci 拒绝**，gain −0.30pp，CI [−5.36,+4.46]，0 个 >0.5 退化、10 improvements；retention 门未运行。
- H1 为空。触发器特异性 + 机制门通过，但 dev_sel 仍达不到 harm_tolerance；当前外化候选仍不能部署。

**safety-mode + retention 门**

- dev_sel 84（k=4，`gate_mode=safety`，`min_delta=0.5`，`harm_tolerance=0.02`）：gain −0.30pp，CI [−3.74,+3.09]，0 个 >0.5 退化；**安全门通过**。
- retention 40（10 个面板已解 + 30 个 warm-start 已解，k=4）：gain +1.25pp，CI [−5.36,+7.93]，但 `n_hurt=13`（任意单次翻转），仅 1 个 >0.5 退化；`retention_max_hurt=0` → **retention_hurt_count 拒绝**；net +0.5。
- H1 仍为空。retention 计数门在 k=4 上把单次翻转当退化；需要外部模型确认是改计数阈值还是使用 `min_regression_delta` 语义。

**feedback KL 的 32 面板评测（1 seed，k=8）**

| adapter | TGC | n | infra |
|---|---:|---:|---:|
| warm_only | 19.14 | 32 | 0 |
| feedback_kl | **16.02** | 32 | 0 |
| θ0 | 14.84 | 32 | 0 |

- feedback−warm = **−3.12pp**，CI [−9.56,+2.42]，p=0.879；feedback−theta0 = +1.17pp，CI [−4.03,+5.47]。
- 17 条反馈蒸馏数据、1 个 seed 下，没有任务成功率优势；不能继续把“反馈蒸馏已有效”作为结论。需要外部模型判断是否扩 seed/数据，或接受负结果。

**feedback 2×2 面板（32 题 × k=8，1 seed）**

| 臂 | 训练 | TGC |
|---|---|---:|
| θ0 | — | 14.84 |
| warm_only | θ0 + warm rehearsal | 18.36 |
| feedback | feedback KL（无 rehearsal） | 17.19 |
| feedback+warm | feedback KL 从 warm_only 出发 | 18.75 |

- feedback−warm = −1.17pp，CI [−5.83,+3.31]；feedback+warm−warm = +0.39pp，CI [−3.93,+5.08]；feedback+warm−feedback = +1.56pp。
- 反馈净效应没有超过外部决策规则要求的 +2pp；按 `final_round_plan` 不应启动 90 GPU·h 全量实验。
- θ0/warm 的 seed 间 SD 已测得 4.77pp（k=1 仪器标定），当前 32 题面板无法可靠分辨 1–2pp。
- retention v3 门在修 `null_regression_p95` 未导入的 NameError 后重跑 `2033174`。

**retention v3（修 import 后）**

- dev_sel 84，safety mode：gain **+2.98pp**，CI [0.69,5.28]，p=0.007，16 improvements / 0 个 >0.5 退化 → 安全门显著通过。
- retention 40：gain −3.75pp，CI [−8.15,+1.25]；`n_hurt=0`（>0.5 幅度），`n_any_drop=13`，`net=−1.5`，`hurt_budget=2` → `retention_net_negative` 拒绝，H1 为空。
- 这是外化候选第一次在 dev_sel 上出现显著正信号，但 retention 净增益为负；按四门规则不能接受。

---

## E18 外化 v4：v3 的正信号没有复现；反馈 2×2 的样本量确认

**目的**：用零假设校准后的 retention 净效应门重跑 endpoint 候选，确认 v3 的 +2.98pp 是否可复现；同时确认 feedback 2×2 的训练样本量是否达到 `final_round_plan` 要求的 ~136 条。

**数据与配置**

- 候选：`runs/full/b2_ext_rec_20261221/round_000/candidate_endpoint.json`（recurrence `after=2`，窄 pattern）。
- dev_sel 84 × k=4，retention 40 × k=4；`gate_mode=safety`、`harm_tolerance=0.02`、`min_regression_delta=0.5`。
- 作业 `2039635`（gpuB 1×H100）。实际加载了 2 个候选（`CAND` 未覆盖默认值，多跑 premature，约 +2h），目标候选结果有效。
- 反馈数据：`runs/b2/s3/feedback_kl_records.jsonl` 只有 **17 条** P0-fix 记录，不是 136 条；教师-only sweep 补到 **139 条**（`runs/b2/s3/feedback_kl_sweep_records.jsonl`，143 条失败轨迹分三遍 `max_tokens` 1200/3000/6000，3 条教师不返回 JSON、1 条泄漏未恢复；按 `steps[:k]` 严格复审 0 泄漏）。

**v4 结果（endpoint）**

| 门 | v3（2026-12-21） | v4（2026-12-22） |
|---|---:|---:|
| dev_sel gain | +2.98pp [0.69,5.28] | **−0.30pp** [−5.75,+5.56] |
| retention net | −1.5 | **−3.25**（floor −2.75） |
| n_hurt / n_any_drop | 0 / 13 | 0 / 21 |
| 判定 | `retention_net_negative` | `retention_net_negative` |

- 同一候选、同一任务、同一 `--seed 100`，dev_sel 方向翻转；四次同比较 −0.30/+1.49/+2.98/−0.30，均值 +0.97pp、SD≈1.6pp。
- retention net 也从未超过噪声带（−1.5）变成带外（−3.25）。**“外化首次稳定正信号”不成立。**

**retention 门实现 bug**

- `net_floor = max(retention_min_net, -null_net)`，而 `retention_min_net` 默认 `0.0` → `max(0,−2.75)=0`，校准失效。
- 已改为默认 `None`，floor = `−null_net`；显式更严格值时仍取 `max`；launcher 不再默认传 `--retention-min-net 0`。
- 用 v4 落盘的 1488 条 rollout 缓存重判（`rec_endpoint_safety_mode_v4b.json`，0 GPU），结论不变：−3.25 < −2.75 → 拒绝。

**结论**

- H1 仍为空；外化 endpoint 线既没有稳定收益，也没有稳定无害。
- 2×2 的“反馈净效应 <+2pp → 不投全量”结论建立在 17 条数据上，不能作为最终决策依据；139 条数据已就绪，等待外部确认 P-C 的规格与预算（实测 84×k8×4 臂约 11 GPU·h/训练 seed，不是 ~2 GPU·h）。
- 证据强度：v4 是同一比较的第 4 次独立运行，足以否定“稳定正信号”，但不足以估计真实效应；跨运行方差仍是主要不确定性。

---

## E19 Track 0/А：失败分布与内化三因子分解（0 GPU）

**目的**：回答两个问题——(1) 状态局部的方法到底覆盖多少失败；(2) 反馈蒸馏的 33 nats 信号丢在哪一环。

**Track 0 失败分布**

- 输入：`runs/b2/s3/feedback_kl_sweep_records.jsonl` 的 139 条教师“首个错误”描述；label-only 教师分类到 9 个粗类（`scripts/classify_failures.py`）。
- 产物：`runs/b2/s3/failure_taxonomy_final.json`。

| 粗类 | n | 占比 | Wilson 95% CI |
|---|---:|---:|---|
| wrong_filter_or_selection | 48 | 34.5% | [27.1, 42.8] |
| auth_or_token | 39 | 28.1% | [21.3, 36.0] |
| incomplete_aggregation | 18 | 12.9% | [8.4, 19.5] |
| **premature_completion** | **16** | **11.5%** | **[7.2, 17.9]** |
| wrong_endpoint_or_param | 8 | 5.8% | [2.9, 10.9] |
| 其余三类 | 10 | 7.2% | — |

- 按 `next_wave_plan` 的判据（≥20% 才支撑 Track C），premature 11.5% 不构成“大目标”；auth 28% 是更大的可机制化目标。

**Track A 三因子**

- 17 个 repaired 状态；reach 用“步数 ≥ k*+1 且决策点观测签名出现”，emit 取 `p0fix_theta0.json` 的 `@star`，complete 取 `q_mean`；产物 `runs/b2/s3/track_a.json`。

| 因子 | θ0 | feedback_s100 |
|---|---:|---:|
| reach | 32.4% | 37.5% |
| emit（token 级 argmax） | 83.4% | — |
| emit（整段精确复现） | **0/17** | — |
| Q̂ | 64.2% | — |
| 观测成功率（17 状态） | 9.6% | 9.6% |
| reach × emit(token) × Q̂ | 14.8% | 16.3% |
| reach × emit(exact) × Q̂ | 0% | 0% |

**结论**

- 损失主要在 **reach**（约 2/3 的 rollout 走不到同一决策状态）和 **精确发射**（0/17），不在续写（Q̂ 64%）。
- token 级 argmax 命中率 83% 会严重高估“换了动作”，不能作为内化有效的证据。
- 证据强度：reach 的观测签名匹配是代理指标，不能区分“同一观测、不同历史”；θ1 的精确发射尚未测。

---

## E20 G1/G2：反馈训练没有翻转决策 token；auth 子类过 40% 门

**G1 — θ1 的精确发射与首 token 翻转（1×V100，8k 上下文，约 8 分钟）**

- 数据：17 个 repaired 状态的 `@star` 记录（`runs/b2/s3/p0fix_star_only.jsonl`）。
- 适配器：`theta0 = warmstart_adapter_3seed`，`feedback = feedback_kl_s100`（17 条反馈蒸馏）。
- 产物：`runs/b2/s3/p0flip.json`。

| 指标 | θ0 | feedback |
|---|---:|---:|
| 首 token argmax 命中目标 | 0/17 | **0/17** |
| 整段精确复现 | 0/17 | 0/17 |
| token 级 argmax 命中率（均值） | 87.3% | 87.4% |
| log10 p_emit（中位数量级） | 约 −30 到 −353 | 基本不变 |

- **首 token 翻转率 = 0/17**。反馈 KL 在约 240 个动作 token 上平均，首 token 只分到约 1/240 的梯度；训练后连第一个决策 token 都没变，token 级命中率也只动 0.1pp。
- 这比任务成功率灵敏得多：**行为不会因为把反馈数据从 17 条扩到 139 条而改变**，除非目标函数改变。

**G2 — auth 子类分解（0 GPU）**

- 39 条 auth 失败：`missing_login_or_session` **18 条（46.2%）**、`wrong_credentials_or_token` 16、`other_auth` 5。
- 判据 ≥40% 通过 → before-action 的 “require_present=登录/会话证据” 形式覆盖 18 条失败；`wrong_credentials` 16 条不是前置条件能修的。
- 产物：`runs/b2/s3/auth_subclasses.json`。

**reach 严格变体（0 GPU）**

- 要求 rollout 前 k* 步动作序列与修复轨迹完全一致：θ0 与 feedback 均为 **14.7%**，签名口径为 32.4%/37.5%。签名匹配确实高估了约 2.2 倍。

---

## E21 G4a/G3′：before-action 特异性审计；训练目标降了但行为没动

**G4a — auth before-action 候选的离线审计（0 GPU）**

- 用 7 个带 `login` 的 app（file_system、phone、simple_note、splitwise、spotify、todoist、venmo）各合成一条规则：`block_pattern = apis.<app>.(?!login|signup)`，`require_present = apis.<app>.login(`。
- 在 30 条成功 + 143 条失败轨迹上模拟（每个 episode 新建 hook，`max_fires` 按 episode 计）。
- 产物：`runs/b2/s3/auth_candidates.json`、`runs/b2/s3/auth_trigger_audit.json`。

| 组件 | 成功侧命中 | 失败侧命中 | lift | 过门 |
|---|---:|---:|---:|---|
| file_system | 3/30 (10.0%) | 30/143 (21.0%) | 2.10 | ✅（边界） |
| phone | 0/30 (0%) | 26/143 (18.2%) | ∞ | ✅ |
| todoist | 3/30 (10.0%) | 13/143 (9.1%) | 0.91 | ❌ |
| simple_note | 6/30 (20.0%) | 20/143 (14.0%) | 0.70 | ❌ |
| spotify | 7/30 (23.3%) | 24/143 (16.8%) | 0.72 | ❌ |
| venmo | 3/30 (10.0%) | 7/143 (4.9%) | 0.49 | ❌ |
| splitwise | 2/30 (6.7%) | 3/143 (2.1%) | 0.31 | ❌ |

- 只有 file_system 与 phone 过“成功侧 ≤10% 且 lift ≥2”。其余 app 的成功轨迹经常**不登录直接调用**（这些任务不要求 auth），规则会误伤。
- 组件声明此前根本走不通：`ComponentCandidate` 没有 `meta` 字段，`to_component()` 会把 `before_action` 丢掉；已补。

**G3′ — 反馈 KL 的训练目标与行为迁移（1×V100，8k，约 12 分钟）**

- 17 个状态的 `@fail` / `@fail_fb` 记录；θ0 vs `feedback_kl_s100`。
- 产物：`runs/b2/s3/p0target.json`。

| 指标 | θ0 | feedback |
|---|---:|---:|
| KL(no-fb ‖ fb)（训练损失本身） | 0.5683 | **0.5000** |
| NLL(failed action, no-fb) | 0.3536 | 0.3687 |
| NLL(failed action, with-fb) | 0.8950 | 0.9036 |
| 首 token：no-fb argmax 与 θ0-with-fb 一致率 | 17.6%（基线） | **17.6%** |

- **训练目标确实下降了**（KL −0.068 nats/token，约 −12%），所以不是训练坏掉；但**行为迁移率完全没有变化**（17.6% → 17.6%）。
- 结论：反馈 KL 的目标函数只搬“不要做 X”，没有搬“该做 Y”；即使目标下降，决策 token 也不动。按外部预案，应转 V2（带反馈生成动作 → 去掉反馈做 CE），并对分叉点附近 token 加权。

**严格 reach 的真实 headroom**

- 严格 reach 子集（前 k* 步动作完全一致）的当前成功率：θ0 **5/20 = 25%**，feedback **7/20 = 35%**；全体成功率 9.6%。
- 完美内化（reach 子集升到 Q̂=64.2%，其余不变）的 rollout 级上限：θ0 15.3%（+5.8pp）、feedback 13.9%（+4.3pp）。
- 外部 `9.4% vs 9.6%` 的比较把“reach×Q̂”与“全体成功率”放在同一分母上；按同一分母重算，状态局部在 17 状态上仍有约 +4~6pp 的空间，只是到 84 题会被稀释到噪声量级。

---

## E22 G4a′/G4b-1 与 V2 生成烟测：验证器正常，学生不会照反馈行动

**G4a′ — 用全部成功轨迹重跑 before-action 特异性审计（0 GPU）**

- 样本：5 个 warm-start seed，成功 175 条、失败 677 条。
- 产物：`runs/b2/s3/auth_trigger_audit_all.json`。

| 组件 | 成功侧 | 失败侧 | lift | 过门 |
|---|---:|---:|---:|---|
| phone | 3/175 (1.7%) | 114/677 (16.8%) | 9.82 | ✅ |
| file_system | 19/175 (10.9%) | 149/677 (22.0%) | 2.03 | ❌（10.9% > 10%） |
| simple_note | 26/175 (14.9%) | 105/677 (15.5%) | 1.04 | ❌ |
| todoist / spotify / venmo / splitwise | 17.1% / 21.7% / 6.9% / 4.6% | — | <1 | ❌ |

- 只有 phone 过门；file_system 差 0.9pp。按外部预案，G4b-1 只带 phone（1 个候选，约 4h）。
- 其余 app 的成功轨迹经常不登录直接调用（任务本身不要求 auth），不能靠放宽 `require_present` 修。

**G4b-1（phone 四门）**

- 已提交 `2045312`（gpuB）与同一作业的 L20 备份 `2045874`；两个都在排队（gpuB 估计开始时间已到 2027-01-02）。

**V2 生成烟测（3 条，1×V100）**

- 验证器 sanity：用 ladder 已修复动作（`22cc237_3`，k=5）走同一续写路径，**Q=1.0**，说明验证器本身正常。
- 生成 3 条，**验证通过 0 条**；产物 `runs/b2/s3/v2_smoke_debug.jsonl`。
- 例子：`22cc237_1` 的反馈明确写 “authenticate the app before retrieving personal data”，模型生成的动作仍是 `apis.phone.search_contacts(query="work")`，没有先登录；另两条引用了前缀里不存在的 `login_result`。
- 结论：V2 的瓶颈在**生成器**——同一个 4B 学生即使带反馈也产不出可执行修复；这不是目标函数的问题。
- 成本：3 条约 24 分钟（串行），139 条约 **18h**，远高于外部估的 1 GPU·h。

**E22 更正（2026-12-22 晚，外部 `a9fe8a3`）**

- “学生不按建议行动”是**过度断言**：n=3 里 2 条是变量接地失败（模型写了 `access_token=login_result[...]`，知道要 token，但变量不在作用域），只有 1 条是真没照做。准确说法是“反馈的意图常被理解，执行接地失败；可靠性问题，不是能力问题”。
- 验证器本身也有两个 bug（已修）：`n=1` + `q>=1.0` 会误杀约 36% 的正确动作（Q̂≈64%）；`stats` 没有失败原因分类。现改为 `n=3`、`q>=0.5`，并输出 `action_errors_immediately` / `runs_but_task_fails` / `verified`。

---

## E23 G4b-1：phone before-action 四门——触发正常，但不修任务

**配置**：phone 组件（`block_pattern=apis.phone.(?!login|signup)`，`require_present=apis.phone.login(`），dev_sel 84 × k=4，retention 40 × k=4，seed 100；作业 `2046117`，gpuB 1×H100，4h03m，0 infra。

**四门**

| 门 | 结果 | 判定 |
|---|---|---|
| 触发器特异性（离线，n=175/677） | 成功侧 1.7%、lift 9.82 | ✅ |
| 机制门 | 未跑（22 状态面板不是 auth 的目标；见下） | — |
| 安全门（dev_sel 84） | **+1.79pp**，CI [−2.56,+6.61]，1 个 >0.5 退化 | ✅（点估计 ≥ −2pp） |
| retention（40） | gain 0.0，CI [−4.61,+4.88]；net **0.0**，`n_hurt=0`，`n_any_drop=10`，null 带 ±2.75 | 代码以 `retention_drop`（CI 下界 −4.6pp < −2pp）拒绝 |

- 结果：`n_accepted=0`，H1 为空；产物 `runs/b2/s3/ext_accept/auth_phone_safety_v5_b.json`。

**触发率与归因**

- 规则在 base rollout 上触发 89/496 = 17.9%，在候选 rollout 上 91/496 = 18.3%（rollout 级，dev_sel+retention 124 题）。
- 按“是否触发”拆 dev 任务（124 题）：

| 子集 | 任务数 | base 成功率 | 候选成功率 | delta |
|---|---:|---:|---:|---:|
| 触发 | 28 | 5.4% | 4.5% | **−0.9pp** |
| 未触发 | 96 | 38.5% | 40.4% | +1.8pp |
| 全体 | 124 | — | — | +1.2pp |

- 组件只作用于触发任务；触发任务的成功率**没有上升**（−0.9pp）。整体 +1.79pp 来自未触发任务的运行间噪声，不是组件效应。
- 结论：**拦截发生了，但没有修好**。phone 的“先登录”提示没有让学生恢复任务；修复率接近 0，而不是外部假设的 30–60%。

**协议问题**

- 外部冻结的通过线写的是“retention 净效应在零假设带内”；实测 net=0.0 在带内。但代码的 retention 门还有一条二级检查 `retention_drop`（CI 下界 < −2pp），本次以 −4.6pp 拒绝。两者冲突，按“冻结口径”未改代码，等外部裁定。
- 机制门未跑：现有的机制门是 22 个面板失败状态（非 auth 类），对 auth 组件没有作用面；需要外部定义 auth 的机制门。

---

## E24 G9：拦截之后学生做了什么；文件门的最终裁定

**G9（0 GPU）**

- 输入：G4b-1 的 91 个拦截事件（phone 候选 rollout）。
- 看拦截后 3 步内的动作（产物 `runs/b2/s3/g9_after_block.json`）：

| 拦截后的行为 | 事件数 | 占比 |
|---|---:|---:|
| 尝试 `apis.phone.login(...)` 但调用报错 | **89** | **97.8%** |
| 登录成功但任务仍失败 | 1 | 1.1% |
| 无关动作 | 1 | 1.1% |
| 原样重试被拦截动作 | 0 | 0% |

- 登录失败的原因几乎都是**参数名不对**：`phone_number` 而不是 `username`（4 个例子里 3 个），或密码/用户名错导致 401/422。
- 解释：学生的**意图正确**（知道要先登录），但**执行接地失败**（不知道 login 的 schema、拿不到正确凭据）。这正是“预填”（harness 替它登录并把 token 放进观测）能修的一类，也是文字提示/拦截修不了的一类。

**v5c：按冻结口径重新裁定**

- 删除 `retention_drop` 二级检查（外部裁定为其遗漏项，不属于冻结口径）后，用缓存 rollout 重判：
  - 安全门 +1.79pp（CI [−2.56,+6.61]），retention net 0.0、`n_hurt=0`、`n_any_drop=10`；
  - **accepted=true**，H1 含 phone 组件（`auth_phone_safety_v5c_H1.json`）。
- 但按 G4b-1 的归因（触发任务 −0.9pp、修复率≈0），记为「**门通过、组件无效**」，不部署、不进入 G4b-2。

---

## E25 G11 与 G7 目标事实：schema 类 38%，成功轨迹里几乎没有 login 行为

**G11（0 GPU）：89 个 login 报错的分类**

| 类别 | n | 占比 |
|---|---:|---:|
| schema（参数名错/未知参数） | 34 | 38.2% |
| credential（401/422/403） | 51 | 57.3% |
| other | 4 | 4.5% |

- schema 类 < 60%，按外部判据，**只注入 `api_docs` 不够**；还需要提供正确的账号凭据（`show_account_passwords` 的 username/password）。
- 报错样例：`Unexpected parameter 'phone_number' ... Allowed parameters are ['username','password']`（schema）；401/422（credential）。

**G7 目标子集的事实**

- 175 条成功轨迹里，只有 **2 条**调用过 `apis.phone.login`；这 2 条都**没有**先查 `api_docs`，其中 1 条用了 `show_account_passwords`。
- 175 条中有 100 条查过 `api_docs`（任意 API），但 phone login 这个具体行为几乎不存在。
- 含义：phone 任务的成功大多来自**环境预认证**，不是“先登录”。按类重放没有可复制的 login 示范；G7 若以“login”为目标，训练集只有 2 条。

---

## E26 G12/G13：凭据指针只覆盖一半；条件触发率显示 phone 认证是任务构成

**G12（0 GPU）：51 个 credential 报错中，登录前是否取过凭据**

- 可匹配 42/51 个事件（9 个因 step 索引/文件匹配失败未计入）：
  - **没取过 `show_account_passwords`：21**（指针可能有用）；
  - 取过但仍失败：21（其中 19 条代码里没用 `account_name` 字段，2 条用了但仍 401/422）。
- 典型失败：只传 `password` 不传 `username`、用 `email=` 而不是 `username=`、取到密码但用户名格式错。
- 含义：**指针只能覆盖约一半**；另一半已经取到凭据但不会正确使用（字段/签名错）。若只做“指针”，上限约 50%。

**G13（0 GPU）：条件触发率**

- 在 5 个 warm-start seed 的全部 rollout 中，**调用过非 login phone API** 的 rollout：
  - 成功：**3 条**，其中未先 login 的 **3/3 = 100%**；
  - 失败：114 条，未先 login 的 **114/114 = 100%**。
- 成功侧只有 3 条，说明 phone 任务的成功大多**根本不调用 phone API**（或环境预认证）；条件成功侧的 100% 是 n=3，不能作为精度估计，但它说明**同一 API 在不同任务里认证要求不同**，代码层无法区分。
- 对组件的影响：规则会误伤这 3 条预认证成功（0.4% 的成功 rollout），绝对量小；但“成功侧 ≤10%”的门在条件口径下无法认证。

---

## E27 G10a′：信息注入修好了登录，但任务仍然失败

**配置**：phone before-action + 合成观测里附 `phone.login` 的 api_docs 签名 + 凭据指针；dev_sel 84 × k=4，retention 40 × k=4，seed 100；作业 `2051290`，gpuB h008，3h56m，0 infra。

**门**

| 门 | 结果 |
|---|---|
| 安全门（dev_sel 84） | **−2.08pp**，CI [−6.45,+3.09]，0 个 >0.5 退化 → `harm` 拒绝（点估计 < −2pp） |
| retention | 未运行（安全门已拒） |
| 机制指标：拦截后 login 报错率 | **97.8%（89/91）→ 24.7%（21/85）** |

**机制分解（85 个拦截事件）**

| 拦截后行为 | G4b-1（纯提示） | G10a′（docs+指针） |
|---|---:|---:|
| login 调用报错 | 89 (97.8%) | **21 (24.7%)** |
| login 成功但任务失败 | 1 | **61** |
| login 成功且任务成功 | 0 | **1** |
| 其它/未尝试 | 1 | 2 |

- 信息注入**确实修好了登录执行**（报错率降 4 倍），这是设计目标。
- 但 61/85 在登录成功后任务仍失败；失败 rollout 的 `stop_reason` 全部是 `completed`（agent 自己收尾），不是步数耗尽。**瓶颈已经移到登录之后的动作正确性**。
- 归因（dev_sel 84）：触发任务 25 个，base 7.0% → 候选 7.0%（**delta 0.0**）；未触发 59 个 −2.97pp（噪声）；全体 −2.08pp。
- 结论：**信息不再缺失，任务仍完不成**；“缺信息”不是这一类失败的主因，登录后的执行才是。外化的第三种形式（信息注入）也未能转化为任务成功率。

---

## E28 E1 prefix 一致性：exact 在所有 k 上都是 0，但首 token 随前缀明显改善

**配置**：17 个 repaired 状态的 a*；teacher-force 前 k 个 token，k ∈ {0,1,5,20,50}；θ0（warmstart adapter）；H100；产物 `runs/b2/s3/e1_prefix_consistency.json`。

| k | n | first_token_match | exact_match_from_k | NLL/token | p_emit(remainder) 中位 log10 | p≥1e-6 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 17 | 35.3% | 0.0% | 0.81 | −61.9 | 0 |
| 1 | 17 | 41.2% | 0.0% | 0.79 | −60.6 | 0 |
| 5 | 17 | 64.7% | 0.0% | 0.73 | −60.6 | 2 |
| 20 | 17 | 64.7% | 0.0% | 0.63 | −48.3 | 2 |
| 50 | 16 | 68.8% | **0.0%** | 0.50 | **−32.6** | 2 |

- **按事前判据**：`exact_match_from_k` 在 k=5/20 没有上升（0%），k=50 仍 0/16；p_emit 中位仍 1e−33 → **概率连乘**分支，idea A 站住。
- **但存在明显的 prefix 依赖**：首 token 命中从 35.3% 升到 68.8%，NLL/token 从 0.81 降到 0.50。说明“给对前文”能改善下一步决策，但**不足以复现整段动作**。
- 逐状态异质：k=50 时 `9a1c4e2_3` 的 remainder p_emit ≈ 0.4（ℓ 低、动作短），其余大多数仍在 1e−9 ~ 1e−228。
- 与 perplexity curse 的区分：他们的失败在给对 prefix 后恢复（EM 回升）；我们即使强制 50 个正确 token，**整段精确复现仍 0/16**，中位 p_emit 仍 1e−33。

**脚本修正记录**：首版只把前缀喂入、在上下文位置算 NLL（~40 nats/token），结果作废（`e1_prefix_consistency_badalign.json`）；当前版本用标准 shift（输入 `pids + tids[:-1]`）。

---

## E29 E1b 门控量对照与 E7/E8 相图：per-token 保序但不看长度，IFD 反向

**E1b（0.2 GPU·h）**

- 17 状态，四种分数：ℓ、per-token ppl（ℓ/L）、IFD = s(A)/s(A|Q)、随机；产物 `runs/b2/s3/e1b_gate_scores.json`。
- Spearman 秩相关：

| 对 | ρ |
|---|---:|
| ℓ ~ per-token ppl | **+0.863** |
| ℓ ~ IFD | **−0.824** |
| ℓ ~ random | +0.061 |
| per-token ppl ~ IFD | −0.900 |

- 高 ℓ（≥292，8 个不可发射状态）在各选择器下的秩中位数（17 个里，秩越大越“值得训练”）：
  - ℓ：13；per-token ppl：13；**IFD：4**。
- 解释：
  - per-token ppl **保序**（ρ=0.86），但它丢掉了长度维度；E1 的阈值是 per-token NLL ≤ 1.609/L，L=500 时是 0.0032，per-token ppl 的绝对值无法表达这一点。
  - IFD 与 ℓ **反向**：它把高 ℓ 状态排在最后（秩 4/17），把低 ℓ 状态排在前面。若用它选“值得训练”的数据，会系统性地避开发射壁垒所在的状态。
  - 这比“IFD 把高 ℓ 排在前”更微妙：它不是盲目高估，而是**结构性地把壁垒状态排除在选择之外**。

**E7/E8（0 GPU）**

- 33 个 clean 档（17 状态）：ℓ 1.16–812，L 38–553；24/33 档 Q̂≥0.5。
- 产物：`runs/b2/s3/e7_e8_phase.json`。
- E8（最短可发射修复，整段 P≥τ 且 Q̂≥0.5）：

| τ | 需要的 ℓ 上限 | 有可行档的状态数 |
|---:|---:|---:|
| 0.5 | 0.69 | 0 |
| 0.2 | 1.61 | **1/17**（`cf6abd2_1`，L=38，ℓ=1.2） |
| 0.05 | 3.00 | 1/17 |
| 0.01 | 4.61 | 1/17 |
| 1e-3 | 6.91 | **2/17**（再加 `5e3a9d2_6`，L=145，ℓ=5.5） |

- 其余 15 个状态的最短“能修好”档 ℓ 在 14.5–812 之间，整段 P_emit 远低于 1e-3。
- 这给“最小充分帮助”一个可操作定义：**在发射约束下最短的、仍能修好任务的动作**；本数据中 17 个状态里只有 1–2 个存在这样的档。

**E1 逐状态补充（k=50）**

- remainder 长度 5–502 token；`p_emit≥1e-6` 的两个状态：
  - `9a1c4e2_3`（rem=5，ℓ=1.0，p≈0.4）；
  - `h1b6e2f_3`（rem=90，ℓ=8.9，p≈1.3e-4）。
- 其余 14 个状态 k=50 的 remainder p_emit 中位仍在 1e-33 量级。

**E29 补：IFD 头部状态的 headroom 自查（0 GPU）**

- 按 IFD 排序的 θ0 面板成功率（`feedback_panel32/matrix.json`）：
  - IFD 前 8 个状态：平均 **15.6%**（5e3a9d2_6 12.5%、9a1c4e2_3 50%、h1b6e2f_3 12.5%、302c169_2 25%、b0a8eae_1 12.5%、f8c2e5b_6 0%、cf6abd2_1 0%、60d0b5b_3 12.5%）；
  - IFD 后 9 个：平均 **4.2%**；
  - 高 ℓ（≥292）8 个：平均 **4.7%**；17 个总体 9.6%。
- 含义：IFD 选中的头部状态成功率是 15.6%，仍有 **84% 的 headroom**——**不是“没有可学空间”的数据**。因此“IFD 选错了对象”只能弱化为：它按“离答案多近”排序，把高 ℓ 状态（4.7%）排到最后；但头部并非已饱和。
- per-token 阈值方向错（ℓ≤θL 随长度放松）独立成立，不依赖这条。

---

## E30 E4 规模轴（4B → 8B）：ℓ 减半、3/17 过门，长动作仍不可发射

> **更正（E72）**：0.428 是两个不同 adapter（4B θ0 vs 8B warm-start+8 轮 action-only）的逐状态比值**均值**，中位 0.478、和之比 0.453；不是同口径规模估计。"ℓ ∝ N^-1.22" 应删除；E36 的"证伪"随之失效。

**配置**：Qwen3-8B，同一批 4B 阶梯产出的 17 个 a\*；8B warm-start（5 seed 成功数据、3 epochs、lr 1e-4、r16/α32）+ 8 遍 action-only（lr 1e-4）+ probe。作业 `2058405`，gpuB h005，约 1.5h。

| 指标 | 4B | 8B |
|---|---:|---:|
| ℓ 平均比值（8B/4B） | — | **0.428** |
| 首 token 翻转 | 0/17 | **3/17** |
| p_emit ≥ 1e−3 的状态 | 2/17 | **3/17** |

**逐状态（节选）**

| task | ℓ_4B | ℓ_8B | L | p_emit_8B | 首 token 翻转 |
|---|---:|---:|---:|---:|---|
| 22cc237_3 | 796 | 382 | 553 | 1.3e−166 | 0 |
| 29caf6f_1 | 480 | 243 | 446 | 2.9e−106 | 0 |
| 2a163ab_3 | 424 | 201 | 382 | 5.1e−88 | 0 |
| s6d9a3f_5 | 482 | 247 | 345 | 5.4e−108 | 0 |
| 5e3a9d2_6 | 11.5 | 0.1 | 145 | **0.93** | 1 |
| cf6abd2_1 | 29.0 | 0.0 | 40 | **0.99** | 1 |
| h1b6e2f_3 | 31.5 | 0.1 | 66 | **0.88** | 1 |

- **ℓ 随规模平均减半（0.428）**，壁垒确实移动；但 14 个长动作状态仍停在 1e−40 ~ 1e−166。
- 只有 3 个状态过门，全部是**短/低 ℓ** 的动作（L 40–145）；长动作（L≥200）一个都没过。
- 事前判据落在"**壁垒随规模移动但不过门**"与"部分短动作在 8B 上可发射"之间：主张应写成"**长动作的发射壁垒跨规模成立；可发射集恰是短/低 ℓ 的那几个状态**"，不能写成"4B 假象"，也不能写成"规模无关"。

---

## E31 E10 正对照：8B 上 8 遍 action-only 在可发射组上 +25pp

**配置**：8B warm-start vs 8B 8-pass action-only（同一数据配方）；面板 22 状态 × k=4；子组：可发射 3 个（`cf6abd2_1`、`h1b6e2f_3`、`5e3a9d2_6`）与不可发射 14 个。作业 `2067846`，gpuB h002，约 1h，0 infra。

| 组 | n | warm8b | arm8b | delta | CI95 | p |
|---|---:|---:|---:|---:|---|---:|
| 全部 | 22 | 10.2% | 19.3% | **+9.09pp** | [1.09, 18.18] | 0.0235 |
| 可发射 | 3 | 8.3% | **33.3%** | **+25.0pp** | [0, 50] | 0.0375 |
| 不可发射 | 14 | 10.7% | 17.9% | +7.14pp | [−3.85, 18.75] | 0.157 |

- **可发射组方向符合判据**（+25pp），但 n=3，CI 宽。
- 不可发射组也 +7.1pp（不显著）：arm 的训练数据是 mix（含所有状态与成功轨迹），这部分增益更像**普通域内重放**，不能归因于发射。
- 这是目前第一个任务级正结果，但证据强度有限：主组 n=3，且 warm 8B 本身只有 8–11% 成功率。
- 产物：`runs/b2/s3/e10.json/matrix.json`（rollouts 在该目录下）。

---

## E32 E10′ replay-only 对照：重放解释了约一半，净效应方向符合判据但不显著

**配置**：`replay8b` = 176 成功 + 17 条重采样成功（193 行，与 arm8b 同行数）；同 8B warm-start、8 遍、lr 1e-4。评测 22 面板 × k=4。作业 `2069822`，gpuB，约 1.5h。

| 组 | n | warm8b | arm8b | replay8b | **arm − replay** | 配对 bootstrap CI |
|---|---:|---:|---:|---:|---:|---|
| 全部 | 22 | 9.1% | 18.2% | 13.6% | **+4.5pp** | [−4.5, +14.8] |
| 可发射 | 3 | 8.3% | 33.3% | 25.0% | **+8.3pp** | [−25.0, +25.0] |
| 不可发射（14 个 repaired） | 14 | — | — | — | +1.8pp | [−8.9, +16.1] |
| 其余 5 个 multi-step | 5 | — | — | — | +10.0pp | [0.0, +20.0] |

- 重放本身带来 +4.5pp（13.6 vs 9.1%），所以 E10 的 +9.09pp 里约一半来自“多训几遍”。
- 净效应（arm − replay）总体 +4.5pp，方向符合判据：可发射组 +8.3pp > 不可发射组 +1.8pp；但所有 CI 都跨 0（可发射组 n=3）。
- 结论：**发射判据的正向预测效度是方向性的，尚未统计显著**；需要更大的可发射集（E9）才能定论。

---

## E33 E9：教师未能产出“≤12 token 的单次调用修复”，17 个状态仅 2 个验证通过

**配置**：17 个 repaired 状态；教师只看指令与决策前轨迹（不看参考解），要求“最短的单次 API 调用”；每条提案拼接后 3 次无帮助续写，Q̂≥0.5 才通过；通过者用 θ0 probe 测 ℓ/L。

**结果**

| 项 | n |
|---|---:|
| 有代码的提案 | 17/17（7 条首轮空回复，8000 token 重试后补齐） |
| 验证通过（Q̂≥0.5） | **2/17** |
| 提案长度（字符） | 80–300；多条硬编码 JWT token |

**两个通过的状态**

| task | Q̂ | L（token） | ℓ(θ0) | p_emit(θ0) |
|---|---:|---:|---:|---:|
| 9a1c4e2_3 | 1.00 | 40 | **92.5** | 6.7e−41 |
| h1b6e2f_3 | 0.67 | 23 | **51.3** | 5.5e−23 |

- 两个都在 ℓ>6.91，**不是可发射的 12-token 修复**；其余 15 个提案连 Q̂≥0.5 都达不到。
- 因此 E9 没有真正检验“压到 ≤12 token 就能发射”的预测：**教师根本没有产出 ≤12-token 的修复**（最短 23 token，且只有 2 条能修好）。
- 这是“提案质量/压缩失败”的负结果，而不是预测被证伪；需要外部的教师 prompt，或允许教师看参考解来写出单次调用修复。

---

## E34 P0-3：面板掉点与 ℓ 无关，“高 ℓ 动作有害”未获支持

**做法**：17 个 repaired 状态，面板（32 题 × k=8）上 `msh − warm` 的逐状态成功率差，与 θ0 的 ℓ（4B）和 8B 的 ℓ 求 Spearman；并报分位数组均值。

| 分组 | n | 平均 delta |
|---|---:|---:|
| ℓ < 25 | 2 | 0.0pp |
| 25 ≤ ℓ < 292 | 7 | **−3.6pp** |
| ℓ ≥ 292 | 8 | **−1.6pp** |

- Spearman(delta, ℓ_4B) = **0.054**；Spearman(delta, ℓ_8B) = **0.12**。
- 逐状态：唯一大幅掉点是 `82e2fac_1`（−38pp，ℓ=342）；其余多为 0。高 ℓ 组没有比中 ℓ 组更差。
- 结论：**“全量内化在高 ℓ 动作上更有害”在本数据上不成立**；面板 delta 基本是噪声，不能作为 CHORD/LUFFY 分歧的裁决证据。

---

## E35 P0-5：ℓ 的 token 类型分解——字面量只占 9.9%

**做法**：对 33 个 clean 档的选定动作，保存逐 token logprob（`probe_repair_nll` 新增 `logprobs` 数组），再按 token 是否位于字符串/数字字面量、是否为标识符/关键字分组。

| 组 | ℓ 占比 |
|---|---:|
| 字面量（字符串、数字） | **9.9%** |
| 决策（关键字、标识符/API 名） | **65.3%** |
| 其他（标点、空白） | 24.8% |

- **字面量远低于 50%**，所以“ℓ 被 JWT/ID 这类随机字面量污染”在本 33 档上不成立；ℓ 主要由决策 token 贡献。
- 但这不排除 E9 的 2 条短修复被字面量主导（它们含 JWT），需要单独看；逐 token 数组已保存在 `p05_logprobs.json`，重分析 0 GPU。
- 结论：判据是否要换成 ℓ_K/Δℓ，取决于 P0-1（生成策略 ℓ_gen）与 E9 两条的分解；目前数据不支持“必须换”。

---

## E36 E4-14B：ℓ 不再随规模下降——两点标度律被第三点证伪

**配置**：Qwen3-14B，同一批 17 个 a\*，同配方 warm-start（5 seed 成功数据、3 epochs、lr 1e-4、r16/α32）+ 8 遍 action-only + probe；逐 token logprob 已保存。作业 `2071782`，gpuB h008，约 2h。

| 指标 | 4B | 8B | 14B |
|---|---:|---:|---:|
| ℓ（17 状态平均比值） | — | 8B/4B = **0.428** | 14B/8B = **0.972**（预测 0.5） |
| 首 token 翻转（相对上一规模） | — | 3/17 | **0/17** |
| p_emit ≥ 1e−3 | 2/17 | 3/17 | **3/17**（同一批） |

- 14B 的 ℓ 与 8B 几乎相同（如 22cc237 382→366、29caf6f 243→227），**没有出现预测的再减半**。
- 三个可发射状态仍是 `5e3a9d2_6`、`cf6abd2_1`、`h1b6e2f_3`，14B 没有新增。
- 结论：**两点外推的 ℓ∝N^−1.22 不成立**；4B→8B 的大幅下降没有延续到 14B。可能是规模收益饱和，也可能与训练配方在 14B 上的拟合有关；无论哪种，都不能再写“需约 200B 才过门”的标度律外推。

---

## E37 14B 配方核查、教师 logprobs 可用性、P0-3′ 的可测性

**14B warm-start 是否欠拟合（0 GPU）**

- 14B warm-start 末段 train loss 0.1017–0.1187；8B 为 0.1020–0.1208，二者几乎相同（起点 0.574 vs 0.647）。
- 因此 **8B→14B 的 ℓ 平台不是“14B 配方欠拟合”造成的**（至少 loss 曲线不支持）；“壁垒在 8B→14B 不移动”可以在本配方下保留，但需注明配方未调。

**教师 logprobs**

- 探针 `2073252`：Ark/DeepSeek 的 chat 接口 **支持 `logprobs=True`**（返回 8 个 token 的 logprobs）。
- 限制：chat API 只给**生成 token** 的 logprobs，不能对任意 `a*` 做 teacher-forcing 打分。P0-1 的 L4 ℓ_gen 只能测“教师自己生成的动作”的 ℓ，而不是原始 a* 的 ℓ；若要测 a*，需要支持 prompt logprobs 的接口或本地教师。

**P0-3′ 的可测性**

- retention 40 与 17 个 repaired 状态只有 **4 个重叠**（60d0b5b_3、82e2fac_1、9a1c4e2_3、b0a8eae_1）。
- retention 40 的其余任务没有 a* 与 ℓ；要按“逐状态 ℓ vs 掉点”做相关，需要先为这 40 个任务各自产生修复动作并测 ℓ，成本远高于 0–1 GPU·h。
- 可行替代：先测 MSH 臂在 retention 40 上的整体掉点（msh vs warm，40×k4×2 ≈ 1.5 GPU·h）；逐状态相关只能在 4 个重叠任务上做（n=4，无功效）。

---

## E38 ℓ_K 逐状态：决策 token 子集仍超阈值 10–72 倍

**做法**：用 `p05_logprobs.json` 的逐 token logprob，按 P0-5 的分类逐状态求决策 token 的 ℓ_K（不采用统一 0.653 比例）。

| state | ℓ (L4) | ℓ_K | K 占比 | ℓ_K / 6.91 |
|---|---:|---:|---:|---:|
| 22cc237_3 | 812 | 496.0 | 0.61 | 71.8 |
| 29caf6f_1 | 490 | 272.0 | 0.56 | 39.4 |
| 2a163ab_3 | 448 | 283.8 | 0.63 | 41.1 |
| 692c77d_1 | 490 | 373.2 | 0.76 | 54.0 |
| 82e2fac_1 | 314 | 226.4 | 0.72 | 32.8 |
| s6d9a3f_5 | 446 | 304.9 | 0.68 | 44.1 |
| 60d0b5b_2 | 340 | 214.7 | 0.63 | 31.1 |
| 771d8fc_3 | 344 | 245.8 | 0.71 | 35.6 |
| f8c2e5b_6 | 142 | 107.8 | 0.76 | 15.6 |
| 302c169_2 | 39.8 | 28.4 | 0.71 | 4.1 |
| 60d0b5b_3 | 39.8 | 31.4 | 0.79 | 4.5 |
| b0a8eae_1 | 70.5 | 62.4 | 0.88 | 9.0 |
| f4a7c2d_1 | 67.0 | 21.1 | 0.32 | 3.1 |
| 9a1c4e2_3 | 14.5 | 4.5 | 0.31 | 0.7 |
| 5e3a9d2_6 | 5.5 | 3.2 | 0.59 | 0.5 |
| cf6abd2_1 | 2.6 | 3.0 | 1.17 | 0.4 |
| h1b6e2f_3 | 5.2 | 5.0 | 0.96 | 0.7 |

- K 占比不是常数（0.31–0.88），不能用统一比例近似。
- 即使只看决策 token，仍有 **12/17 个状态 ℓ_K > 6.91**，最高 72 倍；只有 5 个低于阈值（`5e3a9d2_6`、`9a1c4e2_3`、`cf6abd2_1`、`h1b6e2f_3`、`f4a7c2d_1` 3.1× 接近）。
- 结论：**“字面精确发射过强、排版自由度导致不可发射”被 ℓ_K 结果堵死**；壁垒在决策 token 上仍成立。

**82e2fac_1 的 retention 表现**

- 该任务在 retention 40 的 base rollout（4 次）成功率 **0/4**；在面板（8 次）1/8。
- 因此它在面板上的 −38pp 不是“retention 掉点”；retention 上它本来就没有可掉的空间。n=1 的一致性检查不成立。

---

## E39 retention 集核查：10/40 个任务在 θ0 上是 0/4

**做法**：对 retention 40 的每个任务，取 G4b-1 的 base 轨迹（θ0 = warmstart_adapter_3seed，k=4），算 base 成功率。

- 平均 base 成功率 **38.1%**；**10/40 个任务是 0/4**，包括 `82e2fac_1`、`b0a8eae_1`、`7b2d9f1_1/3/5`、`ce359b5_1` 等。
- 这与“retention = 10 个面板已解 + 30 个 warm-start 已解”的定义不一致：按当前 θ0 的 4 次 rollout，这些“已解”任务里有一半（10/40）一次都没成功。
- 含义：retention 门的“已解任务”标签来自另一个 checkpoint/seed（未记录），不是当前部署学生；因此 retention 的净效应/掉点要在“实际 base 成功”子集上解释，不能假设 base 接近 100%。
- 这不改变 G4b-1 的 retention 数字（net 0.0、`n_hurt=0`），但**“retention 集全是已解任务”这个前提不成立**，需要写进报告。

---

## E40 合成任务 2×3：零样本决策全对，格式主导 ℓ / ℓ_K

**配置**：`msh.synthetic.make_grid(n_per_cell=20)`，D∈{1,3,10} × F∈{short,long}，120 任务；基座 Qwen3-4B-Instruct-2507；score → 8 epoch LoRA → measure。作业 `2073489`，gpuB，约 13 分钟。

**逐格结果（20/格）**

| D | F | ℓ 均值 | ℓ_K 均值 | L_tok | K_tok | 零样本 decision | 训练后 decision | 训练后 literal |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | short | 64.7 | 41.6 | 14.1 | 10.3 | 1.00 | 1.00 | 1.00 |
| 1 | long | 270.0 | 5.0 | 72.5 | 10.9 | 1.00 | 1.00 | 0.20 |
| 3 | short | 69.2 | 46.4 | 43.6 | 32.6 | 1.00 | 1.00 | 1.00 |
| 3 | long | 265.7 | 4.6 | 167.4 | 32.5 | 1.00 | 1.00 | 0.10 |
| 10 | short | 66.7 | 44.5 | 143.0 | 106.7 | 1.00 | 1.00 | 0.95 |
| 10 | long | 275.2 | 4.3 | 507.9 | 105.7 | 1.00 | 1.00 | 0.00 |

**结论（与设计预测的对照）**

- **零样本 decision_match 全格 100%**：任务把“调用序列和参数值”直接写在指令里，模型只需抄写；**没有 headroom**，训练测不出决策层差异（设计文档 §4 要求如实标注）。
- **ℓ 由 F 主导**：long 格约 270，short 格约 65–69，几乎不随 D 变（short 下 D=1/3/10 都在 66 左右）。
- **ℓ_K 也由 F 主导且方向相反**：long 格约 4–5，short 格约 42–46——长格式里的决策 token 反而更容易（可能是注释/变量赋值给了上下文）。
- 训练后 `literal_match`：short 接近 1.0，long 随 D 降到 0.20/0.10/0.00——这正是“格式混淆”的演示；但 `decision_match` 因为天花板无法区分。
- **预测未获支持，但原因是任务太容易（决策全对），不是判据被否证**。需要把参数值从指令中隐藏（要求检索/推理）或加入会出错的决策，才能制造 headroom。

---

## E41 A1 稠密相图：315 个未验证候选全部 ℓ>6.91，80% ℓ_K 也超标

**配置**：教师对 139 条失败轨迹各生成 3 个候选修复（temperature 0.8）；解析出 **315 个 (动作, 状态) 对**，覆盖 124 个任务；不做阶梯验证；对每条只做一次前向，测 ℓ、逐 token logprob、ℓ_K（token 类型构造分类）与 L。作业 `2073409`（教师）+ `2074557`（前向）。

**结果**

| 指标 | 值 |
|---|---|
| 候选数 | 315（124/139 任务有候选） |
| ℓ > 6.91（τ=1e−3） | **315/315 = 100%**，Wilson 95% CI [98.8%, 100%] |
| ℓ_K > 6.91 | **251/315 = 79.7%**，CI [74.9%, 83.8%] |
| K 占比 | 中位 **0.257**（0–0.725） |
| L（token） | 中位 **33**（11–187） |
| Spearman(ℓ, L) | 0.374 |
| Spearman(ℓ_K, L) | 0.310 |

- **样本从小而被选择的 17 个状态扩到 315 个未经验证的候选**，结论不变：所有候选都过不了 τ=1e−3，**80% 连只看决策 token 也过不了**。
- 这批动作的中位长度只有 33 token，仍然 ℓ>6.91——说明“长动作”不是唯一原因；教师在状态上写出的任何新动作，对 θ0 都极不可能。
- K 占比中位 0.257，低于 17 状态（0.61），但 ℓ_K 仍高：决策 token 本身难，不是格式稀释。
- ℓ 与 L 的相关只有 0.374，远低于“ℓ≈0.6L”的线性假设；长度只能解释一部分。

---

## E42 A1 复算（P0-1）：min ℓ=25.6，壁垒集中在 3 个 token

**按任务聚簇重报**（124 个任务，315 行）：

| 量 | 结果 |
|---|---|
| ℓ 分位 | min **25.6** / 10% 43.5 / 25% 52.8 / 50% **67.5** / 75% 82.5 / 90% 100 / max 174 |
| ℓ > 6.91（τ=1e−3） | 315/315；**任务级 124/124**，Wilson [97.0%, 100%]，簇 bootstrap [100%, 100%] |
| ℓ_K 分位 | min 0 / 25% 8.25 / 50% **16.25** / 75% 27.25 / max 77.25 |
| ℓ_K > 6.91 | 251/315 = 79.7%；**任务级 108/124 = 87.1%**，Wilson [80.1%, 91.9%] |
| K_tok=0 | **0**（每条候选都有决策 token） |
| τ 扫描（ℓ） | 1e−1/1e−2/1e−3/1e−4 都是 100% |
| τ 扫描（ℓ_K） | 83.8% / 81.6% / 79.7% / 74.0% |

**greedy-match（此前未报）**

- **315/315 的 `first_mismatch = 0`**；`prefix_match_tokens` 中位 **0**。
- `argmax_match_rate` 中位 **0.861**（teacher-forced 逐位置 argmax 大多正确，但从第 0 个 token 就分叉）。

**logprob 集中度**

- **最差 3 个 token 占 ℓ 的中位 88.2%**；
- 单 token p<0.01 的中位 4 个、p<0.001 的中位 3 个。
- 含义：壁垒不是“整体弥散不可预测”，而是**少数几个几乎不可能的 token**。这给 harness 层的约束解码/特定 token 补全留了空间。

**min ℓ 与可发射动作的差**

- A1 的最小 ℓ 是 **25.6**；三个可发射动作是 2.56 / 5.22 / 5.47，差 **20–23 nats**。
- 因此 315 个教师候选里**没有可发射样本**；P0-2 只能测阈值以上的剂量-反应（仍能回答“ℓ 是否预测 steps-to-emit”）。

**缺失任务**

- 15 个任务没有可解析候选：`34d9492_3, 692c77d_1, 9a1c4e2_1, c901732_2, ccb4494_1, ccb4494_2, ce359b5_2, d0b1f43_1, h1b6e2f_2, 2a163ab_3, 692c77d_2, 7b2d9f1_2, b7a9ee9_2, f8c2e5b_2, t1a4c7e_1`。

---

## E43 P0-3：教师 vs 学生的 ℓ_K 配对（9 状态，9/9 同向）

**做法**：33 个 (状态, 层级) 行测逐 token logprob，按 E38 的 token 分类算 ℓ_K；对每个有 L4 和 L0–L3 的状态，取低层级里 ℓ_K 最小的一条与 L4 配对。

| state | 低层级 | ℓ_K(低) | ℓ_K(L4) | 比值 |
|---|---|---:|---:|---:|
| 302c169_2 | L1 | 28.4 | 132.8 | 4.7× |
| 5e3a9d2_6 | L2 | 3.2 | 40.6 | 12.5× |
| 60d0b5b_3 | L2 | 31.4 | 125.6 | 4.0× |
| 9a1c4e2_3 | L2 | 4.5 | 186.9 | 41.5× |
| b0a8eae_1 | L2 | 62.4 | 74.4 | 1.2× |
| cf6abd2_1 | L2 | 0.0 | 69.7 | 极值 |
| f4a7c2d_1 | L2 | 21.1 | 302.6 | 14.3× |
| f8c2e5b_6 | L3 | 107.8 | 296.0 | 2.7× |
| h1b6e2f_3 | L0 | 5.0 | 150.4 | 30.1× |

- **9/9 教师动作的 ℓ_K 更高**（符号检验单侧 p=0.002）；中位比值 12.5×。
- 结论：教师 vs 学生的差异在**决策 token 上也成立**，不是排版/字面量造成的。

---

## E44 retention “已解”标签来源核查

- `b2_retention40.txt` 由 `35fc14b` 直接加入，无构造脚本；注释称“10 面板已解 + 30 warm-start 已解”。
- 其中 10 个任务在当前 θ0（k=4）是 0/4；这 10 个里只有 1 个属于 panel10_pass，其余 9 个属于“warm-start 已解”的 30。
- 抽查这 9 个在 `warmstart_rollout_s100`（基座模型单次 rollout）的成功：只有 `7b2d9f1_3` 为 True，其余 8 个为 False。
- 结论：retention 的“已解”标签**不是当前 θ0 adapter 的测量**，而是来自基座模型单次 rollout / 早期 checkpoint 的混合标签；因此 retention 集实际是“混合集”，10/40 在 θ0 上无可掉空间。任何 retention 结论都应同时报 base>0 的 30 个任务。

---

## E45 P0-2 逐动作内化探针：133/133 都在 64 步内发射，但 steps 与 ℓ 强相关（ρ=0.91）

**配置**：100 个 A1 分层候选 + 33 个阶梯锚点；每个动作一个新 LoRA（从 θ0 起，r16/α32、lr 1e-4），最多 64 步，log 间隔评测；产物 `runs/b2/s3/internalize_a1.json`。作业 `2077048`，gpuB，约 4h50m。

| 指标 | 结果 |
|---|---|
| 发射（≤64 步） | **133/133** |
| steps 分布 | 0:1, 1:4, 2:2, 4:20, 8:81, 16:19, 32:6 |
| 最终 NLL | 中位 0.0010，最大 0.006 |
| Spearman(steps, ℓ)（100 个 A1 行） | **0.910** |
| Spearman(steps, L) | 0.415 |
| 最低 ℓ 五分位 | 中位 6 步 |
| 最高 ℓ 五分位 | 中位 8 步（均值 10.8） |

- **所有动作都能被逐动作 LoRA 记住**（最终 NLL ~0.001）；没有“绝对不可发射”。
- 但 **steps-to-emit 与 ℓ 强相关（ρ=0.91）**，与长度只有 0.42：ℓ 在剂量意义上预测内化成本，ℓ 是比长度更对的维度。
- 结论要分层写：在**逐动作、64 步、无干扰**的最有利设定下，长动作也可内化；论文里的“不可内化”是**标准混合 SFT 一遍 + 样本间干扰**下的现象，不是容量或绝对发射壁垒。`ℓ` 仍然是有效的**成本预测器**。

---

## E46 P0-a 剂量表面与 E42 补充：B=8 是拐点；最差 token 就是代码围栏

**P0-a（0 GPU，用 `internalize_a1.json` 的 curve）**

| 预算 B | 全体发射率 | ℓ 五分位 q0→q4 |
|---:|---:|---|
| 1 / 2 | 0% | 全 0 |
| 4 | 16% | 48% / 19% / 0% / 11% / 0% |
| 8 | **92%** | 100% / 100% / 100% / 95% / **63%** |
| 16 / 32 / 64 | 100% | 全 1.00 |

- **B=8 是拐点**；B=1（真实配方每动作访问 1 次）发射率为 0。
- A1 子集（100 个）steps 分布：4 步 16 个、8 步 **76** 个、16 步 8 个；tie 质量 76%。
- **ρ(steps, ℓ)=0.910 正好等于该 tie 结构下的理论上限**（完美单调）——序关系很强，但动态范围只有 4→16 步。
- ρ(steps, ℓ/L)=0.377；ρ(steps, ℓ_K)=0.570；**控制 L 后 ρ(steps, ℓ)=0.430**。所以“ℓ 远好于长度”要谨慎：ℓ 与 L 共享方差，偏相关只有 0.43。
- 最终 NLL 中位 0.001（记忆化）。

**E42 补充（0 GPU）**

- **124 个任务里有 34 个（27.4%）至少有一个候选 ℓ_K ≤ 6.91**——这是“该任务能否路由到内化”的决策数（与“多少行超标”方向相反）。
- **最差 3 个 token 的身份**：` ``` ` 出现 **378 次**（几乎每条候选都有），其次是 `print`(80)、`apis`(46)、`_login`(32)、`(access`(31)。
- 这直接证实 lead-in/格式混淆：最差 token 就是代码围栏，而不是纠正动作的决策内容。

---

## E47 P0-b lead-in 重打分：教师差距仍在（9/9，中位 6.0×）；A1 有 6 条变可发射

**做法**：用 θ0 自己生成的 lead-in 垫在候选代码前，只对代码 token 打分；A1 315 条与 33 个阶梯行各跑一次。作业 `2078746`，gpuB，约 1h。

**A1（315 条）**

| 量 | 中位 | min | max |
|---|---:|---:|---:|
| `ell_total_teacher_lead` | 67.0 | 24.9 | 173.5 |
| `ell_code_teacher_lead` | 67.0 | 24.9 | 173.5（A1 本身无散文） |
| `ell_code_own_lead` | **53.5** | **0.0** | 160.7 |
| `ell_own_lead` | 62.4 | 3.3 | 177.1 |

- 266/315 的 `own_lead < teacher_lead`，中位降幅约 20%。
- **6 条候选（来自 5 个任务）在 own-lead 下 ≤6.91**；此前是 0 条。即“100% 不可发射”部分来自裸围栏格式。
- **θ0 自己的 lead-in 并不“近乎确定”**：`ell_own_lead` 中位 62.4——采样出的叙述本身也是高 ℓ，所以只换 lead 不能把 ℓ 压到阈值下。

**阶梯配对（9 个状态，own-lead 口径）**

| state | 低层级 | own-lead ℓ | L4 own-lead ℓ | 比值 |
|---|---|---:|---:|---:|
| 302c169_2 | L1 | 10.9 | 71.9 | 6.6× |
| 5e3a9d2_6 | L2 | 28.7 | 94.8 | 3.3× |
| 60d0b5b_3 | L2 | 9.2 | 55.4 | 6.0× |
| 9a1c4e2_3 | L2 | 15.9 | 410.2 | 25.8× |
| b0a8eae_1 | L2 | 26.8 | 426.5 | 15.9× |
| cf6abd2_1 | L0 | 22.8 | 130.4 | 5.7× |
| f4a7c2d_1 | L2 | 63.1 | 270.0 | 4.3× |
| f8c2e5b_6 | L2 | 51.6 | 201.9 | 3.9× |
| h1b6e2f_3 | L0 | 24.3 | 310.3 | 12.8× |

- **9/9 教师动作的 own-lead ℓ 仍然更高**，中位比值 **6.0×**（教师 lead 口径是 12.5×）。
- 结论：**“教师动作比学生动作更远离 θ0”不是散文造成的**——控制 lead-in 后结论保留，幅度减半。

---

## E48 P0-c-1：ρ=0.910 是序数秩伪影；tie 校正后 ρ(steps,ℓ)=0.566

**重算（scipy.stats.spearmanr，A1 子集 n=100，steps 4:16 / 8:76 / 16:8）**

| 对 | ρ | p |
|---|---:|---:|
| steps ~ ℓ | **0.566** | 8.2e−10 |
| steps ~ ℓ_K | 0.295 | 0.0029 |
| steps ~ L | 0.299 | 0.0025 |
| steps ~ ℓ/L | 0.150 | 0.137 |
| partial ρ(steps, ℓ \| L)（midrank 残差） | 0.510 | — |

- 之前的 0.910 用了**序数秩（不校正 tie）**，在 76% 的 steps 都等于 8 时被机械推向 1.0；**0.910 不可用**。
- tie 校正后：ℓ 仍然是最好的单一预测器（0.566），但只比 L（0.299）高约 1.9 倍；ℓ_K 并不更好（0.295）；ℓ/L 最差（0.150）。
- 控制 L 后 ℓ 的偏相关 0.510，说明 ℓ 有独立于长度的信号，但共享方差很大。
- 结论：“ℓ 远好于长度”必须改为“ℓ 好于长度，但差距约 2 倍，不是数量级”。

---

## E49 P0-c-2 围栏口径：围栏+lead 约占 A1 的 22%；教师差距仍 9/9、6.0×

**更新后的 `rescore_own_leadin.py`（`540089b`）**：新增 `ell_body_own_fence`（θ0 自带围栏、只算正文）与修正后的 `ell_lead_own`。

| 口径（中位） | A1 | 阶梯 |
|---|---:|---:|
| `ell_total_teacher_lead` | 67.0 | 247.0 |
| `ell_code_teacher_lead` | 67.0 | 49.0 |
| `ell_code_own_lead` | 53.5 | 74.6 |
| `ell_body_own_fence` | **53.3** | **74.6** |
| `ell_lead_own`（θ0 自己的叙述） | **5.4** | **7.3** |

- **θ0 自己的 lead-in 很便宜（5–7 nats）**，之前的“62.4”是脚本把整段目标当成 lead 的 bug；已修正。
- **A1 的 body/total 中位 0.777**：围栏+lead 合计约占 22%，不是全部；body 口径下仍有 **6 条（5 个任务）≤6.91**。
- **阶梯的教师 vs 学生配对在 body 口径下仍是 9/9**，中位比值 **6.02×**——与前两个口径一致，围栏对比较无影响，只影响阈值归属。
- 注意：阶梯上 `ell_code_teacher_lead`(49) < `ell_code_own_lead`(74.6)，说明**教师的散文反而让代码更好发**；这加强了“差距在代码而非散文”，也说明“剥掉教师叙述”不是免费的。

---

## E50 P1-b：过量投喂 16 步后，高 ℓ 动作发射了但任务仍不修好

**配置**：17 个 repaired 状态；每个状态一个 16 步 LoRA（从 θ0 起），另加“同剂量、错动作”对照；每状态 main/control/θ0 在该任务上 rollout k=4（max_tokens 512）。作业 `2079990`/`2079991`。

**聚合**

| 臂 | 成功 / rollout |
|---|---:|
| θ0（main 侧 base） | 5/68 |
| main（过量投喂本状态动作） | **9/68** |
| control（同剂量错动作） | **0/68** |

**逐状态（main − control）**

| state | ℓ | delta |
|---|---:|---:|
| cf6abd2_1 | 2.6 | 0.00 |
| h1b6e2f_3 | 5.2 | **+0.75** |
| 5e3a9d2_6 | 5.5 | 0.00 |
| 9a1c4e2_3 | 14.5 | **+1.00** |
| 302c169_2 / 60d0b5b_3 | 39.8 | 0.00 |
| f4a7c2d_1 | 67.0 | 0.00 |
| b0a8eae_1 | 70.5 | +0.25 |
| f8c2e5b_6 | 142.0 | +0.25 |
| **ℓ ≥ 314 的 8 个状态** | 314–812 | **全部 0.00** |

- **Spearman(main−control delta, ℓ) = −0.485**：增益集中在低 ℓ，高 ℓ 组全部为 0。
- 对照臂（错动作、同 16 步）把成功率从 8/68 打到 **0/68**，说明 16 步训练确实改变了行为，不是“没训动”。
- 结论：**“发射”不是瓶颈的终点**。把高 ℓ 动作训练到能发射之后，任务仍然不修好；壁垒从“发射”移到了“泛化/任务迁移”。这与“教师动作比学生动作贵 6×、应从学生分布收割”一致，也是比“发射壁垒”更强、更可辩护的结论。
- 限制：k=4、每状态 4 条 rollout，绝对成功数很小（main 9 vs base 5 vs control 0）；高 ℓ 组 8 个状态全 0 是方向性证据，但单个状态的 CI 很宽。

---

## E51 P1-c pilot：θ0 自采样得到 7 条验证动作，仍无一条 ≤6.91

> 后续更正：整条消息的 ℓ 主要来自散文前言；代码块口径见 E55，paired vs fresh lead 的区别见 E61。

**配置**：30 个状态（按任务最小 ℓ 分层，每层 6 个）× 每状态 6 次 θ0 自采样（共 180 条）；n=2 续写验证 Q̂≥0.5；通过者用 θ0 probe 测 ℓ/L。

**结果**

| 项 | 值 |
|---|---|
| 验证通过 | **7/180（3.9%）**，来自 3 个任务（`q1c4e7f_4`、`cf6abd2_3`、`t3e8b5a_6`） |
| ℓ 范围 | **10.8 – 79.0** |
| ℓ ≤ 6.91 | **0/7** |
| per-token NLL | 0.12 – 0.23（明显低于教师候选的 2+） |

- 自采样确实把动作拉回学生分布（per-token NLL 0.12–0.23；教师候选 ≥2），最小 ℓ 10.8，距阈值只差 1.6×（教师最小 25.6）。
- 但 6 次采样 × 30 状态的通过率只有 3.9%，且没有一条在 4B 上过门。
- 结论：**“从学生分布收割”方向正确，但 4B 上的自采样还没把动作压到可发射区**；可能在 8B 上会过门（per-token 0.23 × L 47 ≈ 10.8，8B 的 ℓ 通常再降 ~10–40%），需要 8B probe 验证。

---

## E52 P1-a 混合 SFT 剂量：混合不比逐动作差，反而更高效

**配置**：40 个 A1 动作（ℓ 五分位各 8），一个共享 LoRA（从 θ0 起，batch1+accum8、lr1e-4），在 epoch ∈ {1,2,4,8} 各训练一次；每预算测 40 个动作的精确发射。作业 `2083038`，gpuB。

| epoch | optimizer steps | 每动作访问 | 发射 |
|---:|---:|---:|---:|
| 1 | 40 | 1 | **9/40 = 22.5%** |
| 2 | 80 | 2 | 14/40 = 35.0% |
| 4 | 160 | 4 | **24/40 = 60.0%** |
| 8 | 320 | 8 | **37/40 = 92.5%** |

**与 P0-2 逐动作曲线对比（同一批动作的 ℓ 分布相近）**

| 每动作访问 | 逐动作 | 混合 |
|---:|---:|---:|
| 1 | **0%** | **22.5%** |
| 4 | 16% | **60%** |
| 8 | 92% | 92.5% |

- **混合训练在每个访问次数上都不低于逐动作**，在 1 和 4 次访问时明显更高：共享 adapter 的更新本身在帮助发射，样本间干扰在这个范围内不是主导。
- 真实配方的“每动作 1 次”本身只有 22.5%（40 步总预算）——而 MSH 实际配方是 174 行、24 步，总步数更少，因此发射率只会更低。
- 结论：**剂量应按“总 optimizer steps + 每动作访问次数”两条一起算**，不能只用 per-action 次数；P0-2 的“B=1 发射率 0%”不应直接外推到混合训练。

---

## E53 P0-2/P0-3：逐状态整数与 E52 的 step 口径

**P0-2：P1-b 逐状态整数（k=4）**

| state | base | main | control |
|---|---:|---:|---:|
| 60d0b5b_3 | 1 | 0 | 0 |
| 82e2fac_1 | 1 | 0 | 0 |
| 9a1c4e2_3 | 2 | **4** | 0 |
| cf6abd2_1 | 1 | 0 | 0 |
| b0a8eae_1 | 0 | 1 | 0 |
| f8c2e5b_6 | 0 | 1 | 0 |
| h1b6e2f_3 | 0 | **3** | 0 |
| 其余 10 个 | 0 | 0 | 0 |
| 合计 | 5 | 9 | 0 |

- **headroom 混淆解开**：8 个 ℓ≥314 的状态里只有 `82e2fac_1` 在 base 有 1 次成功（overfeed 后 0）；其余高 ℓ 状态 base 全 0，本来就没有可提升空间。因此“高 ℓ 全 0”不能作为“高 ℓ 即使发射也无收益”的证据。
- 真正的增益集中在 `9a1c4e2_3`（2→4）、`h1b6e2f_3`（0→3），都是低 ℓ。

**P0-3：E52 的实际 optimizer step**

- `scripts/p1a_mixed.py` 逐行直接 `loss.backward(); opt.step()`，**没有实现 grad_accum**；所以 1 epoch = 40 次 optimizer step（不是 5），每个 step 只看到一个动作（没有方向稀释）。
- 因此 E52 的“混合”实际是**共享 adapter 的逐样本顺序训练**，不是 batch/accum 混合：
  - “按每动作访问次数对齐，混合 ≥ 逐动作”仍然成立（40 步 vs 逐动作 8 步的对比要重算总步数）；
  - **“样本间干扰不是主导”这句话不成立**——E52 里根本没有同一步内的混合 batch 干扰。
  - 真实配方的 174 行 / accum8 / 24 步（方向份额 1/8）仍未被 E52 模拟。
- E52 的“欠剂量 64×”随之退役；剂量应写成 **总 optimizer steps × 纠正样本占比**，并且需要一次真正带 accum 的混合训练来测。

---

### E53 更正（2026-12-26，外部质询后）

上表的 main/control 两臂是**对 E50 旧 rollouts 的重新制表**（`runs/b2/s3/p1b_main_partial.json` / `p1b_control_partial.json`），而那批 rollouts 的 adapter 挂在 raw base、缺 θ0。因此：

- **base 臂有效**（挂的是完整 θ0 LoRA），5/68 保留；
- **main 9/68 与 control 0/68 无效**，应改用 E59 的修正值：**main 9/68（但为正确基底下的新 rollouts）、control 6/68**；
- E53 的"control 0/68"与 E50 相同，不是独立复现，不能作为"错动作有害"的证据。

---

## E54 P0-1 真实 MSH adapter 的精确发射 + P1-c 的 8B probe

**P0-1（0 GPU·h 级；gpuB 33 行 × 2 adapter）**

| 模型 | 精确发射 | L0 | L1 | L2 | L3 | L4 |
|---|---:|---|---|---|---|---|
| θ0 | 1/33 | 0/2 | 0/2 | 1/7 | 0/5 | **0/17** |
| **真实 msh_s100 adapter** | **4/33** | **2/2** | 0/2 | **2/7** | 0/5 | **0/17** |

- 真实 S3 MSH adapter 的精确发射是 **4/33（12.1%）**：`5e3a9d2_6@L2`（ℓ=0.43）、`cf6abd2_1@L0`（ℓ=0.04）、`cf6abd2_1@L2`（ℓ=0.63）、`h1b6e2f_3@L0`（ℓ=1.61）。
- **L4 仍然是 0/17**；L0+L2 是 4/9。所以“标准配方发不出来”不能整体写，应写成：**低层级/低 ℓ 的学生动作能被真实 adapter 发出（4/9），教师 L4 动作仍然 0/17**。
- 这符合剂量解释：低 ℓ 动作所需剂量低，真实配方足够；高 ℓ 动作不够。

**P1-c 的 8B probe（7 条自采样动作）**

| task | ℓ(4B) | ℓ(8B) |
|---|---:|---:|
| cf6abd2_3 | 10.8 | 11.0 |
| cf6abd2_3 | 12.4 | 14.2 |
| q1c4e7f_4 | 19.6 | 46.8 |
| q1c4e7f_4 | 25.0 | 51.8 |
| q1c4e7f_4 | 25.6 | 57.0 |
| t3e8b5a_6 | 61.5 | 84.0 |
| t3e8b5a_6 | 79.0 | 122.0 |

- **0/7 ≤6.91**，且 8B 的 ℓ 没有下降（多数反而上升）——与 E36 的“8B→14B 不移动”一致。
- 因此“自采样 + 更大模型就能过门”不成立；自采样动作的可发射性仍被长度/序列级概率卡住。

---

## E55 P0-5：E51 的 7 条动作，ℓ 主要来自散文前言；只算代码块时 6/7 过门

数据：`runs/b2/s3/p1c_probe.json` 的逐 token logprobs（E51 同一批 7 条），用 SFTDataset 重建监督后缀并逐 token 对齐；代码 `scripts/p05_token_sources.py`，输出 `runs/b2/s3/p05_token_sources.json`、`p05_fence_split.json`。

### 1. 逐 token 集中度

| task | ℓ | tokens | 前 5% token 占 ℓ | 50% ℓ 所需 token 数 | NLL≥1 的 token 数 |
|---|---:|---:|---:|---:|---:|
| q1c4e7f_4 #0 | 18.75 | 159 | 0.613 | 5 | 6 |
| q1c4e7f_4 #1 | 25.38 | 160 | 0.635 | 6 | 10 |
| q1c4e7f_4 #2 | 24.25 | 185 | 0.680 | 6 | 10 |
| cf6abd2_3 #0 | 11.00 | 47 | 0.818 | 1 | 3 |
| cf6abd2_3 #1 | 12.62 | 68 | 0.653 | 3 | 5 |
| t3e8b5a_6 #0 | 61.12 | 347 | 0.697 | 9 | 22 |
| t3e8b5a_6 #1 | 77.50 | 357 | 0.739 | 8 | 23 |

ℓ **不是均匀摊在每个 token 上**：每条的 50% 由 1–9 个 token 承担，前 5% token 占 61–82%。所以 E51 的 per-token 均值（0.12–0.23）会低估尾部；但也没有单一"元凶 token"。

### 2. 散文 vs 代码块（关键）

把每条的最后 assistant 消息按第一个/最后一个 ``` 切成前言 / 代码块：

| task | ℓ | 前言 | 代码块 | 前言占比 |
|---|---:|---:|---:|---:|
| q1c4e7f_4 #0 | 18.75 | 18.50 | **0.25** | 98.7% |
| q1c4e7f_4 #1 | 25.38 | 23.12 | **2.25** | 91.1% |
| q1c4e7f_4 #2 | 24.25 | 19.50 | **4.75** | 80.4% |
| cf6abd2_3 #0 | 11.00 | 4.75 | **6.25** | 43.2% |
| cf6abd2_3 #1 | 12.62 | 4.75 | **7.88** | 37.6% |
| t3e8b5a_6 #0 | 61.12 | 55.88 | **5.25** | 91.4% |
| t3e8b5a_6 #1 | 77.50 | 73.25 | **4.25** | 94.5% |

**6/7 条的代码块 ℓ ≤ 6.91**（只有 `cf6abd2_3 #1` 的 7.88 超过），最小 0.25；而教师候选的最小 ℓ 是 25.6。
`cf6abd2_3` 是唯一接近 50/50 的一条，也是唯一在 E51 表里 ℓ<12 的动作。

### 3. 含义（必须回给外部）

先纠正一个容易写错的点：**教师/阶梯动作也不是纯代码**。33 条 `per_level_repair_only.jsonl` 里 **0 条以 ``` 开头**，教师的 L4 动作同样带一段解释性前言（例：`22cc237_3@L4` 以 "I should not mark the task failed; I need to authenticate..." 开头）。所以"前言"不是学生独有的格式。

- E51 的"0/7 过门"**确实主要是前言计入 ℓ 造成的**，但这不是学生/教师差异，而是**整条 assistant 消息口径**的性质：同样的代码块单独计分时，**教师行也会崩**——`per_level_own_leadin_v2.json` 的 16 条 L0–L3 里，`ell_total_teacher_lead` 13–274，而 `ell_code_teacher_lead` 只有 **0.16–53.2**（例如 `9a1c4e2_3@L2` 14.0 → 0.25）。L4 只更高。
- 只按代码块计，自采样动作是 **0.25–7.88，6/7 ≤ 6.91**；教师 L0–L3 的代码块同样有大量 ≤6.91。**门槛 τ=6.91 在整条消息口径下主要筛选"前言长短"，不是筛选可发射性。**
- 因此 **E51 的序列级"0/7"不能作为方向性证据**；per-token 反差（代码块内 0.12–0.23 vs 教师候选 ≥2）仍成立，但它也受前言稀释影响，需按代码块重算才干净。
- 需要外部拍板：τ 定义在**代码动作**还是**整条消息**。若在代码动作，E51、E1、P0-1 的"精确发射"都应改为只对代码块计分（P0-1 的逐 token logprobs 已存，可离线重算）；若在整条消息，则论文必须承认 τ 依赖前言风格，并控制所有动作的前言格式。

---

## E56 P0-4：消除 lead-in 后，代码体 NLL 主要在参数名与具体标识符，围栏只占 2%

**问题**：E1/E51 的 ℓ 有大量来自"候选以 ``` 开头而 θ0 从不这样开头"的格式错位。P0-4 把候选代码拼在 **θ0 自己生成的 lead-in** 后面，只对代码体逐 token 计分，看剩余 NLL 落在哪些位置。

**方法**：`scripts/rescore_own_leadin.py --dump-tokens`（新增逐行落盘与逐 token 输出），对 16 条 L0–L3 阶梯行（`per_level_L0_L3.jsonl`）生成 θ0 自己的 lead-in，再在 `own_fence + body` 上 teacher-forcing；按字符级区间把每个 token 归到 fence / string / api_name（标识符后接 `(`）/ arg_name（标识符后接 `=`）/ ident / code。聚合脚本 `scripts/p04_profile2.py`。

### 总体（16 行，代码体 NLL 合计 728.2 nats）

| 位置类 | 占比 |
|---|---:|
| code（空白、运算符、未分类片段） | 43.7% |
| **arg_name（参数名）** | **35.7%** |
| string（字符串/字面量） | 9.4% |
| api_name（API 函数名） | 7.7% |
| fence | **2.1%** |
| ident | 1.5% |

### 逐行极值（单 token 可达十几到三十 nats）

- `302c169_2@L1`：闭合围栏 ` `` ` 一个 token **10.75 nats**，占该行 98.8%——唯一被围栏主导的行，且该行代码体只有 21 token。
- `9a1c4e2_3@L2`：`print` **13.92**，占 87.4%；`9a1c4e2_3@L3`：`login` **32.0 nats**。
- `b0a8eae_1@L2`：JWT 片段 `eyJ` **19.06**，字符串类占 84.2%。
- `h1b6e2f_3@L0`：`in` 12.15 + `_task` 9.31，参数名类占 96.2%。
- `cf6abd2_1@L0`：`bucket` 18.84，占 99.9%。
- `f8c2e5b_6@L3`：`print` 18.38、` apis` 17.0、` root` 11.5，分散在多个 token。
- `f4a7c2d_1@L2`：` filename` 27.75（占 44%），`f4a7c2d_1@L3`：` file` 26.12。

### 结论

- **"围栏是主要障碍"不成立**：消除 lead-in 后围栏只占 2.1%，只有一条 21-token 的短代码被它主导。
- 剩余 NLL 的大头是**参数名（35.7%）和具体字面量/标识符**（字符串 9.4% + API 名 7.7%），且高度集中：16 行里几乎每行都有 1–2 个 token 贡献 40–99% 的 ℓ。这与 E1 的"worst token"现象一致，但位置从围栏换成了**具体参数/标识符**。
- 因此方向 B（"哪些位置 NLL 暴涨"）的答案是：**不是语法骨架，而是任务特定的实体名/参数名/字面量**；这更像"世界知识/任务状态记忆"问题，而不是"代码格式"问题。
- n=16，且第一版分类基于字符区间启发式；'code' 类仍占 43.7%，其中包含未识别的多 token 标识符片段（如 ` apis`、` root`、` existing`）。

### 3.1 AST 校准（P0-5，`p04_profile3.py`）

16 行全部能 `ast.parse`。用 AST 节点区间重分类后：

| 位置类 | 占比 |
|---|---:|
| code（空白/运算符/括号/未归类） | 41.9% |
| **ident（变量名/属性名，非调用）** | **36.8%** |
| api_name（调用目标） | 9.7% |
| string | 9.4% |
| fence | 2.1% |
| arg_name（关键字参数名） | **0.2%** |

- 修正：**不是"关键字参数名"贵，而是任务特定的变量名/属性名与字面量贵**（ident 36.8% + string 9.4% + api 9.7% ≈ 56%）；`arg_name` 本身几乎免费（0.2%）。
- 结论方向不变：成本在**任务特定的实体/状态标识符与字面量**，不在语法格式或关键字名；围栏 2.1%。

---

## E57 P1-1：16 步记忆对微扰前缀大多稳健，且与 ℓ 的预注册方向相反

**协议**：P1-b 的 17 个 main adapter（16 步、merged θ0 基底）。对每个状态取训练行，原前缀 vs 微扰前缀（把最后一条观测里的 3 位以上数字 +7、`@gmail.com`→`@example.org`，并追加一句 "The session was refreshed; re-check the current values before acting."），teacher-forcing 测训练监督段（沿用该行原始 `assistant_loss`，含 `code_only`）的精确匹配。作业 `2086464`，输出 `runs/b2/s3/p11_prefix_gen_v2.json`。

### 结果

| 类别 | n |
|---|---:|
| 原前缀精确（orig exact） | **13/17** |
| 微扰后仍精确 | **10/13** |
| 微扰后失效 | 3/13（`cf6abd2_1`、`60d0b5b_3`、`771d8fc_3`） |
| 微扰后反而精确 | 0 |

原前缀不精确的 4 个状态是 `22cc237_3`、`29caf6f_1`、`692c77d_1`、`s6d9a3f_5`；它们的 16 步训练 `final_loss` 都在 1e-2 量级（0.032/0.0098/0.0208/0.0170），本来就没记住，不能算进"扰动"分母。

### 与 ℓ / 层级的关系（13 个已记忆状态）

| task | level | ℓ | 微扰后精确 |
|---|---|---:|---|
| cf6abd2_1 | L0 | 2.6 | **False** |
| h1b6e2f_3 | L0 | 5.2 | True |
| 5e3a9d2_6 | L2 | 5.5 | True |
| 9a1c4e2_3 | L2 | 14.5 | True |
| 302c169_2 | L1 | 39.8 | True |
| 60d0b5b_3 | L2 | 39.8 | **False** |
| f4a7c2d_1 | L2 | 67.0 | True |
| b0a8eae_1 | L2 | 70.5 | True |
| f8c2e5b_6 | L3 | 142.0 | True |
| 82e2fac_1 | L4 | 314.0 | True |
| 60d0b5b_2 | L4 | 340.0 | True |
| 771d8fc_3 | L4 | 344.0 | **False** |
| 2a163ab_3 | L4 | 448.0 | True |

- 存活者 ℓ 中位数 68.8，失效者 39.8；**高 ℓ 的 L4 动作 3/4 在微扰后仍精确**，低 ℓ 的 L0 反而有 1/2 失效。
- **预注册预测"低 ℓ 学生动作能跨前缀泛化、高 ℓ 教师动作只能在死前缀上复现"不成立**，点估计甚至相反。按事前决策规则，这属于"两者都能跨前缀泛化"一栏：**壁垒看起来不是前缀绑定**。
- 但 n=13、微扰只动了数字/邮箱并追加一句；它检验的是"是否无视观测变化"，不是"换一个语义不同的前缀"。3 个失效例子的 NLL 跳到 42–76，说明少数状态确实把动作绑在了具体字面量上。
- 另一个限制：orig exact 用了训练时的监督段（`code_only` 行只比代码块），所以散文差异不计；这与"部署时只要发出代码"一致，但和 E1/E51 的整条消息口径不同。

---

## E58 P1-2：同一批 40 个 A1 动作，逐动作 8 步即 40/40 精确发射（ℓ 全部 >6.91）

**协议**：取 E52/P1-a 完全相同的 40 个 A1 动作（`runs/b2/s3/p1a40_ids.txt`，ℓ 五分位各 8），用 `internalize_probe` 的逐动作协议：每个动作一个全新 LoRA（r=16），merged θ0 基底，lr 1e-4，最多 40 步，在 0/1/2/4/8/16/32/40 步 teacher-forcing 测精确匹配。作业 `2086579`，输出 `runs/b2/s3/p1_2_internalize40.json`。

### 剂量-反应

| 每动作 optimizer step | 精确发射 | 比例 |
|---:|---:|---:|
| 0 | 0/40 | 0% |
| 1 | 0/40 | 0% |
| 2 | 0/40 | 0% |
| 4 | 8/40 | 20% |
| **8** | **40/40** | **100%** |
| 16 / 32 / 40 | 40/40 | 100% |

- 中位 steps-to-emit = **8**；所有动作都在 8 步内记住，没有一条被 40 步预算删失。
- 这 40 个动作的 ℓ 范围 **25.6–91.0**，**全部高于 6.91**；零样本 0/40，8 步后 40/40。

### 与 E52（混合 SFT）对齐

| 每动作访问次数 | 逐动作 | 混合（E52） |
|---:|---:|---:|
| 1 | 0/40（1 步）；4 步 8/40 | 9/40 = 22.5%（=40 总步） |
| 8 | **40/40** | 37/40 = 92.5%（=320 总步） |
| 40 | 40/40 | —（8 epoch 后未测更细） |

- 按**每动作访问 8 次**对齐，逐动作 40/40 vs 混合 37/40，Wilson CI 大幅重叠：**样本间干扰确实不是主导**（与 E52 一致）。
- 按**总步数**对齐，逐动作训一个动作需 8–40 步，而混合 40 步要摊到 40 个动作（每动作 1 次）→ 22.5%；逐动作效率高得多。这是"剂量单位"问题，不是"能不能"。

### 关键含义

- **"ℓ ≤ 6.91 才能发射"作为必要条件不成立**：这 40 条 ℓ 25.6–91，全部在 8 步内精确发射。门槛最多是"零样本可发射"的判据，不是"能否被内化"的判据。
- 双难陷阱的第一只角（"标准配方发不出来"）应改写为**剂量不足**：真实 MSH 的 4/33（E54）是在全数据共享的 100 步预算下测的；按本结果，单动作 8 步即可记住，因此 4/33 更可能是**每动作分到的步数/纠正浓度不足**，而不是"教师动作不可内化"。
- P1-1 的 16 步 adapter 有 13/17 记住，也与此一致（16 步 > 8 步）。
- 局限：steps-to-emit 用的是**训练时的同一前缀**；P1-1 显示微扰下 10/13 仍精确，但"记住"与"跨状态泛化"仍是两件事；n=40，且是 A1 候选（无散文前缀）而非 L4 教师行。

---

## E59 P1-b 重跑（merged θ0 基底）：main 9/68 vs base 5/68，control 6/68 = base 6/68

用 `Qwen3-4B-theta0-merged` 作为服务基底（与「raw base + θ0 adapter」逐位等价，`max_abs=0.0`），重跑 P1-b 的 main 与 control 两臂；协议不变（17 状态 × k=4，seed 100，max_steps 40，max_tokens 512）。

| 臂 | base | arm | Wilson 95% (arm) |
|---|---:|---:|---|
| main（本状态动作） | 5/68 = 7.4% | **9/68 = 13.2%** | [0.071, 0.233] |
| control（下一状态动作） | 6/68 = 8.8% | **6/68 = 8.8%** | [0.041, 0.179] |

- main 的 9 次集中在 4 个状态：`9a1c4e2_3` 4、`b0a8eae_1` 2、`cf6abd2_1` 2、`h1b6e2f_3` 1；`f4a7c2d_1`、`f8c2e5b_6`、`60d0b5b_3`、`82e2fac_1` 等仍为 0。
- **control 臂修正后与 base 完全持平（6 vs 6）**：E50 里 control 0/68 是"adapter 挂在 raw base 上缺 θ0"的伪结果，作废。control 并没有被错动作拖坏，也没有增益。
- main arm 9 vs control arm 6：Wilson CI 大幅重叠，**不显著**；main arm vs base 5 也不显著（与 E50 的统计判断一致）。
- 与旧（错误基底）数字 9/68 恰好相同，但分解不同：旧 base 5、main 9 是"缺 θ0 的 main"；新 main 9 是正确基底下的 9，说明旧 main 的 9 不是基底错误造成的偶然。
- **任务成功率仍不是好指标**：control 在 `f4a7c2d_1` 上 2/4、`9a1c4e2_3` 上 2/4，而 main 在同状态是 0/4；单状态 k=4 的波动足以压过动作差异。

---

## E60 P1-1 剂量 × 泛化：64 步只修好 1/3 个微扰失效状态

对 E57 里 3 个"16 步记住了但微扰后失效"的状态，各重训 32/64 步（same rows, merged θ0, lr 1e-4, fresh LoRA），再测原前缀/微扰前缀。作业 `2091503`，输出 `runs/p11dose_2091503.out`。

| state | ℓ | 16 步 pert | 32 步 pert | 64 步 pert | 64 步 pert NLL |
|---|---:|---|---|---|---:|
| `cf6abd2_1` | 2.6 | False (42.5) | False (43.6) | **False (44.2)** | 44.2 |
| `60d0b5b_3` | 39.8 | False (76.2) | False (86.5) | **False (86.1)** | 86.1 |
| `771d8fc_3` | 344 | False (6.07) | **True (0.03)** | **True (0.014)** | 0.014 |

- 三者原前缀在 32/64 步都精确（train loss 1e-6 量级），所以差异不是"没训进去"。
- **剂量修好了 `771d8fc_3`（ℓ=344，最高），却没修好 `cf6abd2_1`（ℓ=2.6）和 `60d0b5b_3`（ℓ=39.8）**：8× 剂量（8→64 步）仍不能让这两条在微扰前缀下发射。
- 事前规则是二分的（"能修好 ⇒ 纯剂量；仍失效 ⇒ 壁垒在泛化"），实际是**状态分裂 1:2**：剂量是必要不充分，且**失效与 ℓ 方向相反**（最高的 ℓ 被剂量修好，最低的没有）——再次说明 ℓ 不预测泛化。
- 两个仍然失效的状态，微扰后 NLL 基本不随剂量下降（42–44、76–86），说明模型把动作绑在了原前缀的具体字面量上；加剂量只是把这条绑定训得更死。
- n=3，只能写"存在两种状态"；不能给比例。

---

## E61 P0-4：自采样动作的代码 ℓ 只在"自己的采样前言"下便宜（fresh lead 下 0/7）

数据：E51 的 7 条自采样动作。两种条件：

- **paired**：用采样时模型自己写的那段前言（P0-5 的代码块 ℓ）；
- **fresh**：用 θ0 在该状态重新 greedy 生成的前言（`p1c_own_lead_fresh.json`，作业 `2091615`）。

| 动作 | 整条 ℓ | paired 代码 ℓ | fresh 代码 ℓ | 教师前言下代码 ℓ |
|---|---:|---:|---:|---:|
| q1c4e7f_4 #0 | 18.75 | **0.25** | 66.36 | 0.52 |
| q1c4e7f_4 #1 | 25.38 | **2.25** | 67.85 | 2.34 |
| q1c4e7f_4 #2 | 24.25 | **4.75** | 71.56 | 5.16 |
| cf6abd2_3 #0 | 11.00 | **6.25** | 7.58 | 7.17 |
| cf6abd2_3 #1 | 12.62 | 7.88 | 10.97 | 7.59 |
| t3e8b5a_6 #0 | 61.12 | **5.25** | 12.73 | 6.42 |
| t3e8b5a_6 #1 | 77.50 | **4.25** | 18.24 | 4.32 |

- **paired 口径 6/7 ≤ 6.91；fresh 口径 0/7 ≤ 6.91**。
- fresh lead 下，自采样代码的 ℓ（7.58–71.56）与 A1 教师候选（median 53.5）没有数量级差异；A1 的 6/315 本来就是 **fresh lead** 口径。
- 因此 **"自采样 6/7 vs 教师 6/315、45×"不是同口径比较**：那是"自采样 paired vs 教师 fresh"。同口径（都 fresh）是 **0/7 vs 6/315**，方向反过来（虽然 0/7 的 CI 宽）。
- 机制解释：低 ℓ 依赖**前言与代码的联合采样**；换一段 greedy 前言，代码的上下文分布变了，ℓ 回到 10–70。这与 `rescore_own_leadin.py` 文档里"互换了前言会 raise ℓ"的预测一致。
- 对论文的含义：不能写"学生自写的修复代码几乎免费"；只能写"**在其自身采样轨迹的前言条件下**接近免费"，而部署时若重新生成前言，代码概率会显著下降。E51 的"per-token 0.12 vs 教师 ≥2"仍成立（同一条轨迹内），但序列级阈值的比较必须同口径。

---

## E62 P1-3：自采样扩到 60 状态——17 条验证动作，同口径 enrichment 从 45× 回落到 11×

**协议**：`feedback_kl_sweep_records.jsonl` 里按 min A1 ℓ 分层抽 60 个状态（`--per-stratum 12`），每状态 6 次 θ0 采样、Q̂≥0.5 验证 2 次；作业 `2091654`（采样/验证）与 `2093256`（probe）、`2093364`（fresh own-lead）。输出 `p1c60_candidates.jsonl`、`p1c60_summary.json`、`p1c60_probe.json`、`p1c60_own_lead_fresh.json`、`p1c60_fence_split.json`。

### 产出

| 项 | 值 |
|---|---:|
| 状态数 | 60 |
| 采样次数 | 360 |
| 验证动作 | **17** |
| 有验证动作的状态 | 10（16.7%） |
| 每样本产出率 | 17/360 = **4.7%**（E51 是 3.9%） |

17 条来自 10 个状态，其中 5 个状态有 2–3 条；聚簇仍存在，但比 E51 的 7 条 / 3 任务好。

### 代码 ℓ（整条 vs paired vs fresh）

| 口径 | ≤6.91 | Wilson 95% | min | median |
|---|---:|---|---:|---:|
| 整条消息 | 1/17 | [0.01, 0.27] | 2.17 | 40.0 |
| paired 代码块 | **8/17** | [0.26, 0.69] | 0.0 | 12.25 |
| fresh own-lead 代码 | **3/17** | [0.06, 0.41] | 0.0 | 35.29 |

### 与教师候选（A1，fresh 口径 6/315）比较

| 比较 | 过门 | Fisher 单侧 | OR |
|---|---|---:|---:|
| **fresh（同口径）** | 3/17 vs 6/315 | **p = 0.0078** | **11.0×** |
| paired（不同口径） | 8/17 vs 6/315 | p = 1.9e-8 | 45.8× |

- **扩样后，"45×"降到 11×**：E51 的 6/7 是小样本高估；同口径的可靠估计是 **~11×（p=0.008）**。
- paired 的 45× 只在"用采样时的同一段前言"下成立；换 fresh 前言后部分动作变贵（`f6d9b4e_2` 90–97、`t1a4c7e_4` 98.8），部分仍便宜（`302c169_2` 0、`f6d9b4e_1` 0.9–4.9）。
- 结论方向保留：**学生自采样分布对"过门代码"仍有约一个数量级的富集**，但效应远小于小样本读数；且 10 个状态里仍只有 10 个有产出，产出率 4.7%。
- n 纪律：17 条 / 10 状态，聚簇；Wilson 已按条算，cluster bootstrap 未做。写论文应报 11×（同口径）并注明 paired 45× 的口径依赖。

---

## E63 P0-6/7/8/9：第二阶段判据的正式检验、状态级检验、统一口径表

> **撤回说明（2026-12-26e）**：P0-6 的"扰动 NLL 预测泛化"被裁定退役——stale NLL 最高的两个状态实际精确，唯一真失效排第 4/6。精确置换检验实现（`p06_exact.py`）保留，但被检验的量不再作为判据。

### P0-6 相关之差的 bootstrap（13 个已记忆状态）

| 量 | 值 |
|---|---:|
| Spearman(扰动 NLL, 存活) | **−0.683** |
| Spearman(ℓ, 存活) | **+0.122** |
| 差值（前−后） | **−0.805** |
| bootstrap 95% CI（20k，状态重采样） | **[−1.484, 0.000]** |
| 差值 >0 的重采样比例 | **0 / 19,328** |
| 差值 =0（全存活 tie）的比例 | 8.3% |

- 点估计与"扰动 NLL 更好"一致；**没有任何一次重采样出现正值**。
- 但按事前规则"CI 不含 0 才成立"，上界正好是 0.0（来自 8.3% 的全 tie 重采样），**处于边界**：不能宣称通过，也不能说反向。如实报"方向一致、CI 触 0"。
- n=13、3 个失效状态；秩相关的 bootstrap 在小 n 下不稳定。

### P0-7 状态级检验（E62 的聚簇）

| 集合 | 状态/任务级过门率 |
|---|---|
| θ0 自采样（60 状态，fresh 代码 ≤6.91） | **2/60 = 3.3%** |
| A1 教师候选（124 任务，fresh 代码 ≤6.91） | **5/124 = 4.0%** |

Fisher 单侧 **p = 0.728，OR = 0.82** ⇒ **状态级没有富集**。候选级的 3/17 vs 6/315（OR 11.0）几乎全部来自 2 个状态（`f6d9b4e_1` 2 条、`302c169_2` 1 条）。按事前规则：**9.3×/11× 降级为方向性，不作主张**。

### P0-8 统一口径表（paired vs fresh）

| 集合 | paired 代码 ≤6.91 | fresh 代码 ≤6.91 |
|---|---|---|
| θ0 自采样 17 条（E62） | **8/17 条；6/10 状态** | **3/17 条；2/60 状态** |
| θ0 自采样 7 条（E51） | 6/7 条 | 0/7 条 |
| 阶梯 L0–L3（16 行） | **10/16 行**（min 0.16） | **0/16 行**（min 9.22） |
| A1 教师（315 条） | —（无前言可配） | **6/315 条；5/124 任务** |

- paired 与 fresh 的差是**系统性**的：同一批代码，换一段 θ0 重新生成的前言，过门率从 8/17 掉到 3/17、从 10/16 掉到 0/16。**"低 ℓ"依赖"前言与代码来自同一段采样"。**
- 同口径头条只能是 **fresh vs fresh**：自采样 3/17 vs A1 6/315，率比 9.3×、OR 11.0×、Fisher p=0.0078；但 P0-7 使其降级。

### P0-9 完整 17 状态两阶段表

| state | ℓ | 原前缀 | 原 NLL | 扰动 NLL | 存活 |
|---|---:|---|---:|---:|---|
| cf6abd2_1 | 2.6 | ✓ | 0.00 | 42.5 | ✗ |
| h1b6e2f_3 | 5.2 | ✓ | 0.00 | 0.00 | ✓ |
| 5e3a9d2_6 | 5.5 | ✓ | 0.00 | 0.00 | ✓ |
| 9a1c4e2_3 | 14.5 | ✓ | 0.00 | 0.00 | ✓ |
| 302c169_2 | 39.8 | ✓ | 0.01 | 0.01 | ✓ |
| 60d0b5b_3 | 39.8 | ✓ | 0.01 | 76.2 | ✗ |
| f4a7c2d_1 | 67.0 | ✓ | 0.05 | 0.09 | ✓ |
| b0a8eae_1 | 70.5 | ✓ | 0.00 | 0.01 | ✓ |
| f8c2e5b_6 | 142 | ✓ | 0.17 | 0.75 | ✓ |
| 82e2fac_1 | 314 | ✓ | 3.52 | 3.96 | ✓ |
| 60d0b5b_2 | 340 | ✓ | 2.84 | 3.15 | ✓ |
| 771d8fc_3 | 344 | ✓ | 4.65 | 6.07 | ✗ |
| 2a163ab_3 | 448 | ✓ | 6.87 | 8.11 | ✓ |
| s6d9a3f_5 | 446 | ✗ | 13.2 | 18.0 | （未记住） |
| 29caf6f_1 | 490 | ✗ | 8.96 | 10.1 | （未记住） |
| 692c77d_1 | 490 | ✗ | 22.3 | 24.3 | （未记住） |
| 22cc237_3 | 812 | ✗ | 58.7 | 64.0 | （未记住） |

- 4 个未记住状态（ℓ 446–812）扰动 NLL 10–64，按"两阶段"它们停在第一阶段，不参与第二阶段统计。
- 第二阶段只有 13 行；`302c169_2` 与 `60d0b5b_3` 的 ℓ 相同（39.8）而扰动 NLL 0.01 vs 76.2，是最锋利的单对证据。

---

## E64 P1-4：近阈值带 4 状态加量全部变稳；远阈值带 2 状态不动

> **撤回说明（2026-12-26e）**："远带剂量无效"建立在 E65 的 stale-target 评分上；一致变体下 `cf6abd2_3`/`60d0b5b_3` 在 16 步即可精确发射新值。E64 的剂量-稳定性观察保留，但"远带不可救"的解释作废。

对扰动 NLL 落在 3–10 的 4 个已记忆状态（`60d0b5b_2` 3.15、`82e2fac_1` 3.96、`771d8fc_3` 6.07、`2a163ab_3` 8.11）重训 32/64 步并测原/扰动前缀；作业 `2093923`。

| state | ℓ | 16 步扰动 | 32 步 | 64 步 |
|---|---:|---|---|---|
| 60d0b5b_2 | 340 | 精确 3.15 | 精确 **0.32** | 精确 **0.006** |
| 82e2fac_1 | 314 | 精确 3.96 | 精确 **0.057** | 精确 **0.005** |
| 771d8fc_3 | 344 | **失效 6.07** | 精确 **0.03** | 精确 **0.014** |
| 2a163ab_3 | 448 | 精确 8.11 | 精确 **0.072** | 精确 **0.010** |

- **近阈值带 4/4 在加量后扰动 NLL 单调下降**（到 0.005–0.32），`771d8fc_3` 从失效转为精确。
- 对照 E60 的远阈值带：`cf6abd2_1`（42.5）与 `60d0b5b_3`（76.2）加到 64 步仍失效，NLL 反而微升（44.2、86.1）。
- 因此"**剂量只在已经够得着时有用**"在 6 个状态上方向一致：近带 4/4 改善，远带 0/2 改善。n=6，写方向；阈值 4–6 仍是事后观察，不作正式阈值。

---

## E65 P1-5：剂量 × 泛化曲面（**已撤回：目标是陈旧的，见 E66**）

> **撤回说明（2026-12-26e）**：E65 的 p1/p2 只改前缀、目标仍写旧值；模型实际从上下文复制新值，按旧目标打分才判"失效"。一致变体下 `cf6abd2_1`、`60d0b5b_3` 都精确（NLL 1.4e-4、0.010）。本节的"数字绑定"解释作废，仅保留为 **stale-target 方法学反例**。

## E65 原文（已作废）

13 个已记忆状态 × 剂量 {16,32,64} × 3 种扰动（p1 数字+邮箱+note、p2 只改数字、p3 只加 note）。16 步直接加载 P1-b adapter，32/64 新训；作业 `2094314`，输出 `runs/b2/s3/p15_surface.json`（39 行）。

### 曲面（扰动 NLL；exact 三位依次 p1/p2/p3）

| state | ℓ | 16 步 | 32 步 | 64 步 |
|---|---:|---|---|---|
| cf6abd2_1 | 2.6 | 42.5/42.4/**0.00** 001 | 44.2/43.2/**0.00** 001 | 43.4/42.7/**0.00** 001 |
| h1b6e2f_3 | 5.2 | 0/0/0 111 | 0/0/0 111 | 0/0/0 111 |
| 5e3a9d2_6 | 5.5 | 0/0/0 111 | 0/0/0 111 | 0/0/0 111 |
| 9a1c4e2_3 | 14.5 | 0/0/0 111 | 0/0/0 111 | 0/0/0 111 |
| 302c169_2 | 39.8 | 0.01 111 | 0 111 | 0 111 |
| 60d0b5b_3 | 39.8 | 76.2/82.9/**0.01** 001 | 85.1/90.6/**0.00** 001 | 85.4/90.6/**0.00** 001 |
| f4a7c2d_1 | 67 | 0.09 111 | 0.01 111 | 0.01 111 |
| b0a8eae_1 | 70.5 | 0 111 | 0 111 | 0 111 |
| f8c2e5b_6 | 142 | 0.75 111 | 0.06 111 | 0.02 111 |
| 82e2fac_1 | 314 | 3.96 111 | 0.79/0.02/1.01 010 | 0.01 111 |
| 60d0b5b_2 | 340 | 3.15 111 | 0.15 111 | 0.01 111 |
| 771d8fc_3 | 344 | 6.07/4.96/5.47 001 | 0.03 111 | 0.02 111 |
| 2a163ab_3 | 448 | 8.11 111 | 0.07 111 | 0.01 111 |

（p1/p2/p3 的前缀条件分别为：数字+邮箱+note / 只改数字 / 只加 note；NLL 是求和，部分"精确但 NLL>0"是 argmax 全对但概率未饱和。）

### 三条结论

1. **追加 note（p3）在所有 13 个状态、所有剂量下都精确**（p3 NLL 0–5.47，多数 0）。⇒ 之前测到的"扰动失效"**完全由改写具体数字/邮箱驱动，与文本长度或新增指令无关**。
2. **只有两个状态对数字敏感且剂量无效**：`cf6abd2_1`（42→43→43）与 `60d0b5b_3`（83→91→91），p2 也失败。它们是**字面量绑定**，加剂量只把绑定训得更死。
3. **其余 11 个状态在 16→64 步单调收敛到 ~0**（p1 NLL 单调不增 11/13）；`82e2fac_1` 在 32 步的 p1/p3 是 argmax 边界抖动（NLL<1.1 但 exact 0），64 步全部精确。
4. 因此 P1-5 的"泛化"实际上是**字面量不变性**：换掉动作依赖的数字就失效，追加中性文本则无影响。论文的"第二阶段判据"应写成"**对语义相关改写的稳定性**"，而不是泛泛的"换前缀"。

### 与 P0-6 的关系

P0-6 的扰动 NLL 排序主要由"是否数字绑定"决定：两个远阈值失败状态正是数字绑定（42.5、76.2）；存活状态多为 digit-independent 或仅边界抖动。秩相关 −0.683 因此更像是"字面量依赖度"的代理，而非泛化能力。

---

## E66 P1-6/P1-8：一致改值变体下 12/13 精确——E65 的"字面量绑定"是目标未更新的评分假象

**关键设计差异**：E65 的 p1/p2 只改**前缀**里的数字，**目标仍写旧值**；如果模型从上下文复制新值，按旧目标打分就会判"失效"。本实验同时改**前缀与目标**，给第 5 组留出值，看能否发出与新上下文一致的代码。

### P1-8（`p18`，16 步 adapter，13 个已记忆状态）

| state | 值个数 | 留出变体 exact | NLL |
|---|---:|---|---:|
| 60d0b5b_2 | 1 | **True** | 3.09 |
| 60d0b5b_3 | 1 | **True** | 0.010 |
| 771d8fc_3 | 1 | **True** | 4.74 |
| cf6abd2_1 | 1 | **True** | 0.00014 |
| f8c2e5b_6 | 1 | **True** | 0.184 |
| 2a163ab_3 | 2 | **False** | 31.9 |
| 其余 7 个（无数字/ID 值） | 0 | True | 0–3.49 |

- **12/13 精确**；唯一失败的 `2a163ab_3` 的值是 `range(10)`、`page_limit=10`、`>=50`——**算法参数，不是从前缀复制的实体值**。
- `cf6abd2_1`（E65 的"永不恢复"之一）在一致变体上 NLL=1.4e-4；`60d0b5b_3`（另一个）0.01。⇒ **E65 的"数字字面量绑定、剂量无效"结论作废**：模型不是不会泛化，而是在正确地复制上下文里的新值；按旧目标打分才显得失败。

### P1-6（`p16`，值增广 k=4 + 留出第 5 组，同剂量 32 步对照）

| state | aug exact (NLL) | ctrl exact (NLL) |
|---|---|---|
| 60d0b5b_2 | True (1.0e-4) | True (0.058) |
| 60d0b5b_3 | True (2.1e-5) | True (0.0027) |
| 771d8fc_3 | True (7.4e-5) | True (0.012) |
| cf6abd2_1 | True (1.4e-6) | True (5.4e-5) |
| f8c2e5b_6 | True (8.4e-5) | True (0.011) |
| 2a163ab_3 | False (11.3) | False (57.6) |

- 增广与不增广**都**能精确发射留出变体（除 2a163ab_3）；增广只是把 NLL 降低 1–2 个数量级。
- 因此"值增广能解除绑定"的预测**无法被这个设计检验**：不增广的对照已经成功（因为值可从前缀复制）。真正失败的 `2a163ab_3` 也不是"值增广"能解决的——它是算法常数。

### 对 E65 / E64 的更正

- E65 的 p2/p1 "失效"（`cf6abd2_1` 42、`60d0b5b_3` 76–91）是**目标陈旧**造成的评分假象；一致变体下两者都通过。
- E64 的"远阈值带剂量无效"也随之失去解释：不是剂量救不了泛化，而是评分目标没有随前缀更新。
- 仍然成立的是：**追加中性文本（p3）不影响发射**；失败只出现在"改了前缀但目标没改"的测量里。
- 仍需回答的问题：真实部署中目标应由模型自己生成（不是给定），所以"从上下文复制"是否等于"参数化技能"仍需一个**生成式**测试（让模型自己写动作，再执行验证），而不是 teacher-forcing 旧目标。

**数据**：`runs/b2/s3/p18_consistent_variant.json`、`p16_value_aug.json`；脚本 `scripts/p18_consistent_variant.py`、`p16_value_aug.py`、`litvar.py`。

---

## E67 P1-9：遮蔽前缀里的实体值 → 5/6 有值状态立即失效（上下文接地的直接证据）

对 6 个有数字/ID/邮箱值的已记忆状态，把该值在前缀所有出现处替换成占位符（数字→等长 0、邮箱→redacted@example.com、其他→等长 X），**目标动作保持不变**，用 16 步 adapter teacher-forcing 测精确发射。作业 `2096729`，输出 `runs/b2/s3/p19_value_mask.json`。

| state | 值 | 前缀出现次数 | 遮蔽后 exact | NLL |
|---|---|---:|---|---:|
| 60d0b5b_2 | corwils@gmail.com | 4 | **False** | 26.4 |
| 60d0b5b_3 | 6097 | 1 | **False** | 52.0 |
| 771d8fc_3 | 5708520672 | 8 | **False** | 14.3 |
| cf6abd2_1 | 318 | 1 | **False** | 20.8 |
| f8c2e5b_6 | ~/recovery_archive_3694/ | 17 | **False** | 66.7 |
| 2a163ab_3 | 10（算法常数） | 2 | **True** | 7.2 |

- **5/6 失效**，与事前预测一致（5/6 失败）。被遮蔽的值只在前缀出现 1–17 次，模型无法从别处得到它们。
- 唯一通过的 `2a163ab_3` 的 `10` 是 `range(10)`/`page_limit=10` 这类**算法常数**，本来就不该从上下文推断；模型靠记忆中的常数发出，不需要上下文。
- 与 E66 合起来：**16 步 SFT 学到的是"在该状态下从上下文取实体值 + 固定操作 schema"**；值在上下文里 → 新值也能正确发出；值被拿走 → 立即失效。这不是"字面量记忆"，也不是"参数化知识"，而是**上下文接地**。
- 对 MSH 的含义：内化能覆盖**操作 schema**，不能覆盖**环境事实**（凭据、ID、实体名必须来自外化侧的信息获取）。这与项目"环境凭据永远留在外化侧"的结论一致。
- 限制：n=6、teacher-forcing、单模型；遮蔽方式（等长占位）本身可能影响 tokenization，但 6 个里有 5 个失效、1 个通过的模式与值类型完全对应。

---

## E68 P1-10：一致版 p4 只覆盖 1 个状态；p4 三版均不足以判定"数字特有"

- **p4-broad（`p17`）**：替换代码里所有字母字符串（含 `access_token`、`phone_number` 参数名），2a163ab 改 47 处、82e2fac 改 50 处，9/9 "失效"——破坏上下文，不可用。
- **p4-names（`p17b`）**：只改最后观测里的人名/邮箱，目标不更新 → stale-target 假象；4 个有值状态里 3 个精确、`60d0b5b_3` 失效（27.8），但不可判定。
- **p4-consistent（`p110`）**：只取代码里的"实体值"（非 snake_case、非格式串），但自动提取混入 `success`、`email`、`receiver`、`password` 这类通用词，前后缀一起替换仍破坏语义；**不可用**。
- **p4-names-consistent（`p110b`）**：严格只取"两个大写词的人名/标题"或邮箱，并要求出现在前缀。13 个状态里**只有 `60d0b5b_2` 一个**满足；它在一致变体下精确（NLL 2.88）。
- 结论：**自动抽取无法给出足够的非数字实体值样本来判定"绑定是否数字特有"**；要回答需要人工标注每个状态的关键实体值，或改用生成式执行验证。P1-10 记为"未完成/不可判定"，不写结论。

---

## E69 P2-1：8B 的 16 步记忆阈值左移到 ℓ≈314（4B ≈447）

> 行集更正：E69 的 33 行含非 chosen 行；同一批 17 个 chosen 行的干净比较见 E70（314 vs 447，0.70×；归一化 0.63×）。

用已有的 `runs/b2/warmstart_adapter_8b`（与 4B 同配方），对 33 条阶梯行跑 `internalize_probe`（16 步预算），ℓ_8B 由 `probe_repair_nll` 计算。作业 `2096734`，阶段 2 完成；阶段 3（40 个 A1）与阶段 4（教师溢价）在跑。

| 项 | 4B | 8B |
|---|---:|---:|
| 16 步内记住 | 13/17（0.125 剂量当量下的 E57 子集） | **28/33** |
| 已记住的最大 ℓ | 448 | **300**（`2a163ab_3@L4`） |
| 未记住的最小 ℓ | 446 | **328**（`692c77d_1@L4`） |
| 阈值 | ≈447 | **≈314** |

- 8B 的阈值约为 4B 的 **0.70×**，方向与"更大模型所需剂量更少"一致；但不是 E30 外推的 0.43×，规模收益比预期小。
- 8B 的 steps-to-emit 在 2–16 之间，28 条全部 ≤16；未记住的 5 条 ℓ_8B 328–580，与已记住的最大 300 分离。
- 限制：ℓ 口径是 `probe_repair_nll` 的整条消息 ℓ（含前言），与 E57 的 4B 表同口径；n=33、单环境。阶段 3/4 完成后补 A1 发射率与教师溢价。

### E69 补充：阶段 3/4 完成

**A1 40 条（8 步预算）**

| 每动作 step | 8B | 4B（E58） |
|---|---:|---:|
| 0 / 1 / 2 | 0/40 | 0/40 |
| 4 | **16/40 = 40%** | 8/40 = 20% |
| 8 | **40/40** | 40/40 |

- 8B 在低剂量点（4 步）明显更快，8 步两者都饱和；中位 steps-to-emit 仍为 8。

**教师溢价（own-lead 口径，9 对）**

| state | 低层级 own-lead ℓ | L4 own-lead ℓ | 比值 |
|---|---:|---:|---:|
| 302c169_2 | 18.8 | 36.3 | 1.93 |
| 5e3a9d2_6 | 16.1 | 60.4 | 3.76 |
| 60d0b5b_3 | 3.4 | 53.1 | 15.4 |
| 9a1c4e2_3 | 0.0 | 258.2 | —（下溢） |
| b0a8eae_1 | 14.0 | 268.3 | 19.1 |
| cf6abd2_1 | 3.0 | 72.4 | 24.1 |
| f4a7c2d_1 | 61.2 | 155.4 | 2.54 |
| f8c2e5b_6 | 21.7 | 116.6 | 5.38 |
| h1b6e2f_3 | 32.1 | 192.3 | 5.99 |

- **9/9 教师动作更远，中位比值 5.99×**——与 4B 的 6.0× 几乎相同。教师溢价的幅度**不随规模缩小**。
- 结论（P2-1）：剂量律有规模轴（阈值 447→314，约 0.70×），但"教师动作贵 ~6×"是稳定的配方/分布效应，不是 4B 特例。

---

## E70 P0-14/15：同一批 17 个 chosen 行上，8B 阈值 314（0.70×）；归一化后 0.63×

P0-14/P0-15 修正：4B 与 8B 必须用**同一批 17 个 chosen 行**比较。数据 `runs/b2/s3/p0_14_thresholds.json`。

| 量 | 4B | 8B |
|---|---:|---:|
| 16 步内记住 | 13/17 | 13/17 |
| 已记住的最大 ℓ | 448 | 300 |
| 未记住的最小 ℓ | 446 | 328 |
| 边界 | **重叠（446/448）** | 分离（300/328，差 28 nats） |
| 阈值（中点） | 447 | **314（0.70×）** |
| 同批行 ℓ 中位数 | 142 | **159** |
| 归一化阈值（阈值/中位 ℓ） | 3.15 | **1.97（0.63×）** |

- 原始阈值左移 30%，归一化阈值也下降 37%：**不是"所有 ℓ 都变小"造成的**；8B 在自身 ℓ 分布上确实能内化相对更难的 action。
- 但 **E30 的 ℓ_8B≈0.43·ℓ_4B 在这批行上不成立**：逐行比值 0.56–3.38，中位 **0.83**；低 ℓ 行 8B 反而更高（`h1b6e2f_3` 3.38×）。所以"8B 能记住难 1.63× 的动作"这一换算不能直接写；应报原始与归一化两个口径。
- 8B 的边界更宽（28 nats vs 4B 的 2 nats），阈值位置的不确定性更大；n=17、单 warm-start adapter。
- 候选级证据（同 40 个 A1、同剂量）：4 步 20%→40%，8 步都 40/40——这条行集一致，是"所需剂量随规模下降"更干净的主证据。

---

## E71 P2-2：换族（Mistral-7B）复现教师溢价 9/9、中位 5.06×；剂量侧不可比

**设置**：`model/Mistral-7B-Instruct-v0.3`（hf-mirror 下载）；warm-start SFT 用**同一批 175 条 b2 记录**（4B 生成），3 epochs/lr1e-4/accum8；数据转成严格交替格式（合并相邻 user，assistant 监督不变）。作业 `2100076`。

### 教师溢价（own-lead，9 对）

| state | 低层级 own-lead ℓ | L4 own-lead ℓ | 比值 |
|---|---:|---:|---:|
| 302c169_2 | 5.11 | 25.33 | 4.95 |
| 5e3a9d2_6 | 16.44 | 66.95 | 4.07 |
| 60d0b5b_3 | 3.75 | 57.49 | 15.35 |
| 9a1c4e2_3 | 0.57 | 282.87 | 496×（下溢放大） |
| b0a8eae_1 | 5.60 | 301.22 | 53.8 |
| cf6abd2_1 | 20.24 | 92.16 | 4.55 |
| f4a7c2d_1 | 103.51 | 168.71 | 1.63 |
| f8c2e5b_6 | 23.07 | 116.62 | 5.06 |
| h1b6e2f_3 | 28.24 | 197.54 | 6.99 |

- **9/9 教师动作更远，中位比值 5.06×**（Qwen 4B 6.0×、8B 5.99×）。⇒ "教师纠正动作比学生自己的贵 ~6×"**跨族复现**。
- 两个极端比值（496×、53.8×）来自低层级 ℓ 很小（0.57、5.6）时的除法放大；中位数不受影响。

### 剂量侧（不可作规模轴）

| 项 | Mistral-7B | Qwen3-4B | Qwen3-8B |
|---|---:|---:|---:|
| 17 chosen 行 16 步内记住 | **17/17** | 13/17 | 13/17 |
| 记住所需最大步数 | **8** | 16（4 条未记住） | 16（4 条未记住） |
| A1：2 步发射 | **31/40** | 0/40 | 0/40 |
| A1：4 步发射 | **39/40** | 8/40 | 16/40 |
| A1：8 步发射 | 40/40 | 40/40 | 40/40 |

- Mistral 在这套 warm-start 下内化极快；**但不能当作"换族剂量更小"的干净证据**：它的 warm-start 数据来自 4B（不是 Mistral 自己的轨迹），且 tokenizer/architecture 不同，数据分布与 token 化都不可比。
- 能写的是：**教师溢价这一条在换族后仍成立**；剂量轴需要 Mistral 自己的 warm-start rollout 才能比较（成本远高于 4–6 GPU·h）。

### 限制

- 单族替换（一个非 Qwen 模型）、单环境、warm-start 数据源不匹配；
- ℓ 口径为整条消息；教师溢价用 own-lead 代码 ℓ，与 Qwen E47/E69 同口径。

---

## E72 P0-17/18/19：0.428 的来源、warm-start 混淆确认、ℓ 分布是压缩

### P0-17：E30 的 0.428 是"两个不同 adapter 的逐状态比值均值"

复现：`runs/b2/s3/p0fix_theta0.json['theta0']` 的 `@star` ℓ（4B **theta0，无 action-only**）与 `runs/b2/s3/e4_8b.json['e4_8b']` 的 ℓ（8B **warm-start + 8 轮 action-only**）逐状态相除。

| 统计 | 值 |
|---|---:|
| 状态数 | 17 |
| 均值（E30 的 0.428） | **0.4279** |
| 中位 | **0.4777** |
| 和之比 Σ8B/Σ4B | 0.4534 |
| 最小 / 最大 | 0.0003 / 1.144 |

- **0.428 不是同一口径的估计**：4B 是 θ0，8B 多了 8 轮 action-only 训练；且它是**未加权逐状态比值的均值**，被 3 个近零比值（0.0003/0.004/0.006）拉低。
- 外部"算术上不可能"的判断基于"P0-15 那批行"；实际 E30 用的是另一批 `@star` 行、另一个 8B adapter。**两边都不该把这个数当规模律。**
- 干净的同口径比较见 E70：同一批 17 chosen 行、都从 θ0 出发，逐行比值中位 0.83，阈值 314/447。
- **裁定建议**：删除"ℓ ∝ N^-1.22"；E36 的 0.972 仍是一个有效测量，但不能再写成"证伪了 0.5× 预测"——那个预测从未成立。

### P0-18：8B 的 warm-start 数据也是 4B 生成的

`scripts/b2_e4_8b.slurm` 显示 `warmstart_adapter_8b` 用 `data/sft/b2_warmstart_3seed.jsonl` 训练——**与 4B/Mistral 同一份 4B rollout 数据**。⇒ 8B 的 5.99× 与 Mistral 的 5.06× 都是**上界**（被打分模型在动作作者的数据上训过）；只有 4B 的 6.0× 干净。

### P0-19：ℓ 分布是"压缩"，不是平移

同一批 17 个 chosen 行：

| 分位 | 4B | 8B |
|---|---:|---:|
| min | 2.6 | 4.7 |
| 25% | 27.1 | 19.9 |
| 50% | **142** | **159** |
| 75% | 447 | 314 |
| max | 812 | 580 |
| 极差 | 809 | 575 |

- 中位**升高**（1.12×），极差**收窄到 0.71×**：8B 的 ℓ 分布更集中，不是整体缩小。
- 所以原始阈值 0.70× 部分度量"分布收窄"；归一化阈值 0.63× 更接近"相对难度下降"，但 n=17、8B 边界宽 28 nats，只能作旁证。
- 记住率 13/17 vs 13/17 相同，不能写"8B 更容易内化"。

---

## E73 P2-2b：零训练、零数据复用的 base 口径教师溢价（Qwen4B 9.69×、Mistral 4.27×；8B 重跑中）

对 33 个阶梯行做 own-lead 重打分（**不挂任何 adapter**），取低层级 vs L4 的 9 对。作业 `2102065`；Qwen3-8B base 在 400 token 内 29/33 没写出代码围栏，已用 1500 token 重跑（`2102788`）。

| 模型（base，无 adapter） | 9 对方向 | 中位倍数 | 范围 |
|---|---:|---:|---|
| Qwen3-4B-Instruct-2507 | **9/9** | **9.69×** | 3.08–292（含低 ℓ 下溢） |
| Mistral-7B-Instruct-v0.3 | **9/9** | **4.27×** | 1.39–18.4 |
| Qwen3-8B | **5/5**（1500-token lead；33 行里 20 行才写出围栏） | **4.25×** | 1.76–9.61 |

- **两个族在零训练口径下都 9/9 正向，中位 4.3–9.7×**；方向与量级都与 warm-start 口径（4B 6.0×、8B 5.99×、Mistral 5.06×）一致。
- 这排除了"被打分模型在动作作者数据上训过"的混淆：base 模型从未见过这些动作，教师动作仍然更远。
- 极端值（292×）来自低层级 ℓ≈0.25 的除法放大；中位数稳健。报告时同时给中位与 9/9 符号检验（p=0.0039）。
- Qwen3-8B base 的行为差异（不写代码、先写长散文）本身值得记录：1500-token lead 下仍有 13/33 不写围栏，只能配 5 对；5/5 方向一致、中位 4.25×。warm-start adapter 才会稳定进入代码模式。
- 三族 base 口径汇总：**Qwen3-4B 9/9（9.69×）、Mistral-7B 9/9（4.27×）、Qwen3-8B 5/5（4.25×）**。方向与量级都支持"教师动作更远离学生分布"，且零训练、零数据复用。

---

## E74 P0-B ④a：换新鲜前言 → 发射 13/13 → 6/13（剪刀差第二刃的发射证据）

对 E57 的 13 个已记忆状态，保持代码目标不变、把其前言替换为 θ0 在该前缀下**新鲜贪心生成的前言**（生成到 ```python 为止，再把原代码接上），用 16 步 adapter teacher-forcing 测**代码段精确发射**。作业 `2103469`（A6000）。

| 结果 | n |
|---|---:|
| 原前缀、原目标（E57） | **13/13** |
| 新鲜前言、同一代码 | **6/13** |
| 失败的首错位置 | 全部 first_mismatch=0（首个代码 token） |
| 失败的 NLL 范围 | 4.78–24.5 |

逐状态：通过 6 个（`2a163ab_3`、`302c169_2`、`60d0b5b_3`、`9a1c4e2_3`、`f4a7c2d_1`、`h1b6e2f_3`）；失败 7 个（`5e3a9d2_6` 7.2、`60d0b5b_2` 10.7、`771d8fc_3` 6.9、`82e2fac_1` 4.8、`b0a8eae_1` 24.5、`cf6abd2_1` 5.3、`f8c2e5b_6` 14.7）。

- **这是剪刀差的第二刃**：此前只有"换新鲜散文 → 代码 ℓ 涨 9×"的 ℓ 证据；现在同一操作让**发射率从 100% 降到 46%**。
- 与接地结果并列：**值不变（留出新值 5/6 精确）却对同轮前言极度脆弱（6/13）**——"选择性泛化"的发射版成立。
- 失败 NLL 不大（4.8–24.5）但 exact 断在首 token：模型在新鲜前言后期望的代码入口与实际拼接不一致，属"散文–代码对齐"问题，不是完全不会。
- 对照：只追加中性 note（E65 p3）13/13 通过 ⇒ 不是"文本变长/多一句"导致，而是**前言内容与代码的联合采样关系**。
- 限制：n=13、单模型、fresh lead 由 θ0 贪心生成；orig cell 用 E57 的逐行结果（本作业脚本的 orig 分支曾强制 full 监督，已修，不影响 fresh cell）。

---

## E75 P0-22/23 + P0-A2：辛普森复现、配对口径、纯教师内部无相关

### P0-22：辛普森检验（`scripts/p022_simpson.py`，`runs/b2/s3/p022_simpson.json`）

| 子集 | n | ρ(ℓ,Q̂) |
|---|---:|---:|
| 全部 | 33 | **+0.689** |
| 仅 L4 | 17 | **+0.075** |
| 仅 L0–L3 | 16 | **−0.011** |
| 仅 L0–L2 | 11 | −0.520 |
| 仅 L2–L3 | 12 | −0.201 |
| 层级内中心化 | 33 | **−0.179** |

层级均值：L0 3.9/0.29、L1 34.0/0.25、L2 65.5/0.39、L3 76.5/0.65、L4 355.9/0.96。与外部数字逐项一致；`+0.689` 是作者（层级）效应。

### P0-23：配对口径（`runs/b2/s3/p023_pairs.json`）

9 个状态：ℓ 更高 **9/9**（两种对照）；Q̂ 更高 **9/9**（min-ℓ 对照）/ **8/9 含 1 平**（max-Q̂ 对照；`60d0b5b_3` L3=L4=1.00）。

### P0-A2：纯教师 A1 候选的 Q̂

25 个候选（315 里按 ℓ 分层各 5），每候选 2×8=16 次续写；作业 `2103470`（A6000）。

| 量 | 值 |
|---|---:|
| 候选数 | 25 |
| Q̂>0 | 10 |
| **ρ(ℓ, Q̂)（教师内部）** | **+0.114（p=0.586）** |

- **教师动作内部，ℓ 不预测 Q̂**。⇒ "Two Masters" 作为**普适相关**死刑；只剩"阶梯选择规则层面"的配对事实（同状态 L4 vs 低层级：ℓ 9/9、Q̂ 8–9/9）。
- Q̂ 方差存在（0、0.06、0.81、0.94、1.00），不是 range restriction；所以这个零相关不是"没方差"造成的。
- 与 P0-22 合起来：**组间（作者）效应 + 组内零相关**，正是辛普森结构。

### 与 E74（④a）合起来的主线

- 筛选层：教师贵 4–10×（跨族、base 口径）；同状态内"Q̂ 高的动作 ℓ 也高"是选择规则事实；
- 获取层：付够剂量 → 上下文接地（值不变 5/6、遮蔽 5/6 失效）；
- 执行层：**换同轮前言 → 发射 13/13 → 6/13**（E74），值不变却对前言极脆。
⇒ 主线改为 *What Does Corrective SFT Actually Internalize?*（三维解剖 + 选择性泛化剪刀差）；"Two Masters" 降为 Discussion。

---

## E76 P1-A：Prose–Code Bridge——对教师代码有效（224 vs 278 fresh），对 L0–L3 无效

33 条阶梯行，三种前言条件下只对代码计 ℓ：paired（原始消息里的前言）、fresh（θ0 贪心生成）、bridge（把代码给 θ0，要求它写一段风格一致的前言）。作业 `2103944`（A6000）。

| 层级 | n | paired | fresh | bridge |
|---|---:|---:|---:|---:|
| L0–L3 | 16 | **4.9** | 30.9 | 46.9 |
| L4 | 17 | 235.1 | 278.1 | **224.3** |

配对比较：
- **L4**：bridge 比 fresh 低 **15/17**（中位 −49.2），且与 paired 基本持平（中位 +11.4，8/17 更低）⇒ **预测 (a)≈(c)<(b) 成立**：教师代码配学生风格但**条件于代码**的前言，能消除大部分"外来散文"惩罚。
- **L0–L3**：fresh 比 paired 差 15/16（中位 +25.5），bridge 比 paired 差 15/16（中位 +35.1），且 bridge 比 fresh 还略差（中位 +8.0）⇒ **对模型自己采样的动作，bridge 指令反而破坏原有的散文–代码联合分布**。
- 结论：**关键变量是"前言与代码的对齐"，不是"前言作者"**——但"对齐"不能靠事后指令生成来伪造；L0–L3 的 own prose 是最优，L4 的 bridge 只能追平教师 own prose。
- 限制：n=33（L0–L3 16、L4 17）；bridge 用一条固定指令生成 200 token，未做提示工程；ℓ 为代码段求和。

---

## E77 P1-C：过量投喂 adapter 上的 reach 重测——关键 API 触发率 0.5（旧测量 14.7%）

对 17 个阶梯状态，用**另一条 rollout seed 的前缀**（seed 101–103，取第一个步数 ≥k* 的轨迹），让对应的 `main_<t>`（16 步）adapter 生成 2 个动作；关键 API 定义为参考修复代码中出现的所有 `apis.*.*(` 调用，生成代码里出现任一即算触发。作业 `2104105`（A6000）。

| 结果 | n |
|---|---:|
| 状态数 | 17 |
| 两次都触发 | 8（`22cc237_3`、`29caf6f_1`、`302c169_2`、`60d0b5b_2`、`692c77d_1`、`771d8fc_3`、`82e2fac_1`、`9a1c4e2_3`） |
| 两次都未触发 | 6（`2a163ab_3`、`60d0b5b_3`、`b0a8eae_1`、`cf6abd2_1`、`f8c2e5b_6`、`s6d9a3f_5`） |
| 混合/空输出 | 3（`5e3a9d2_6` 1/2；`f4a7c2d_1`、`h1b6e2f_3` 生成空） |
| **总触发率（34 次生成）** | **0.50** |

- 旧测量 **14.7%** 是在 θ0/feedback 臂上；在过量投喂的 main adapter 上，reach 明显更高（~50%），但仍有一半状态换轨迹后不触发。
- 这个 0.5 是**宽松上界**：只要参考代码里任一 API（含 `apis.phone.login`、`complete_task` 这类通用调用）出现就算触发；严格"决定性 API"口径会更低。
- 与 E59 的任务成功率（9/68 vs 6/68 不显著）对照：reach 还有一半，说明执行层断裂不是全断，而是**触发不稳定**。
- 限制：每状态 n=2 次生成、前缀只换 seed 不改值；3 个状态有空输出（生成异常按未触发计），需要下一轮修。

---

## E78 口径与 n 纪律更正（P0-24/P0-25）

1. **E74 的配对检验**：同 13 个状态、同代码、同值，7 个从发射变为不发射、0 个反向 ⇒ **精确 McNemar 单侧 p=0.0078**（双侧 0.0156）。**论文写"13/13 → 6/13（配对 McNemar p=0.0078）"，不写"掉到 46%"**（6/13 的 Wilson CI [0.232, 0.709] 太宽）。
2. **E75 的 ρ 区间**：n=25 时 Spearman SE≈0.204，ρ=+0.114 的 95% 区间约 **[−0.29, +0.51]** ⇒ **只能排除 |ρ|>0.5**；论文写"没有强相关"，不写"无关系"。
3. **E77 的口径更正**：旧 14.7% 是**严格前缀动作序列匹配**；E77 的 50% 是**宽松的任一 `apis.*(` 出现**。**两者不可比，禁止写成"reach 从 14.7% 提高到 50%"**。
4. **E77 的混合/空输出单列**：`5e3a9d2_6`（1/2）、`f4a7c2d_1`（空）、`h1b6e2f_3`（空）既不算全触发也不算全不触发；分母应只含 14 个干净状态（8 全触发、6 全不触发），宽松口径率 = 8/14 = **0.571**（不是 0.50）。34 次生成的有效 n≈17。
5. 可写的定性结论：**过量投喂后换一条 rollout 前缀，约一半的干净状态仍完全不触发关键 API**（8/14 触发）——执行层"触发不稳定"。

---

## E79 P1-D：fresh-前言失败状态加量（**口径已更正，见 E83**）

> 更正："5/7 结构性"在 n=7 下不成立（精确二项 p=0.453，Wilson [0.359,0.918]）；只能写"到 64 步 5 个仍失败、2 个被救回"。

7 个 E74 fresh-前言失败状态，重训 32/64 步，重测 fresh 前言与 bridge 前言下的代码发射。作业 `2104176`（A6000）。

| state | ℓ | fresh 16 | fresh 32 | fresh 64 | bridge 16/32/64 |
|---|---:|---|---|---|---|
| 5e3a9d2_6 | 5.5 | ✗ | ✗ | **✗** | ✗/✗/✗ |
| 60d0b5b_2 | 340 | ✗ | ✗ | **✗** | ✓/✗/✗ |
| 771d8fc_3 | 344 | ✗ | **✓** | **✓** | ✓/✓/✓ |
| 82e2fac_1 | 314 | ✗ | ✗ | **✗** | ✗/✗/✗ |
| b0a8eae_1 | 70.5 | ✗ | **✓** | **✓** | ✗/✗/✗ |
| cf6abd2_1 | 2.6 | ✗ | ✗ | **✗** | ✗/✗/✗ |
| f8c2e5b_6 | 142 | ✗ | ✗ | **✗** | ✗/✗/✗ |

- **2/7 被剂量救回**（`771d8fc_3`、`b0a8eae_1`，均是 fresh-16 的 NLL 较低者：6.87、24.5）；**5/7 加到 64 步仍不发射**（NLL 6.9–19.6，甚至随剂量微升）。
- 按事前规则"多数救回 ⇒ 剂量假象"：**5/7 不救回 ⇒ 前言脆主要是结构性的**；但 2/7 说明它也有剂量边界，不能写成"任何剂量都无效"。
- **bridge 前言在 6 个非失败状态上 6/6 反而失败**；在失败状态上只有 `771d8fc_3` 三档都通过。⇒ **事后指令生成的"假对齐"不能替代原生联合分布**（与 E76 一致）。
- 结论（主线）：**"值不变 / 前言脆"的剪刀差成立**，但前言刃有剂量边界：低 NLL 的边界状态可被救回，大多数结构性。n=7，写"5/7 结构、2/7 可救"，不给比例。

---

## E80 P1-E：28 个 A1 有值动作的 2×4 主图（①②③；④b 在跑）

从 E58 的 40 个 A1 动作里选 28 个代码含数字/ID/邮箱的，各训 8 步 adapter，测四格。作业 `2105269`（A6000）；④b 因 vLLM 环境无 AppWorld 失败，另用预生成前缀补（`2105417`）。

| 格 | 条件 | 精确发射 |
|---|---|---:|
| ① 原 | 原前缀/原值/原目标 | **28/28** |
| ② 留出新值 | 前缀+目标一起改（第 5 组） | **20/28 = 71%** |
| ③ 遮蔽值 | 前缀值遮蔽，目标原值 | **5/28 = 18%** |
| ④a 换新鲜前言 | 见 E74（13 个阶梯状态） | 6/13 |
| ④b 换轨迹前缀 | 另一 rollout seed 的前缀，目标原值（一致性标记） | 进行中 |

- **值不变性在 A1 扩样上成立**：71% 能在从未见过的新值上精确发射；**遮蔽后只剩 18%** ⇒ 大多数动作依赖上下文取值。
- 与阶梯 13 状态的 5/6、5/6 方向一致；n 从 6 扩到 28 后，值接地不是小样本现象。
- 失败的 8 个 newval 中，多数是值嵌在字符串/路径或动作含多个值；遮蔽仍通过的 5 个多是不依赖被遮蔽值的动作。
- ④b 的 `consistent` 标记记录"目标值是否也出现在另一条前缀里"；**只有 consistent=True 的行才计入轨迹脆性分析**（避免 stale-target）。

### E80 补充：④b 换轨迹前缀——一致前缀 4/19 精确（21%）

28 个 A1 动作，用另一条 rollout seed 的前缀（AppWorld 环境离线预生成），目标保持原动作；记录目标值是否也出现在新前缀里（consistent）。作业 `2105417`。

| 类别 | n | 精确发射 |
|---|---:|---:|
| consistent=True（目标值在新前缀里） | 19 | **4（21%）** |
| consistent=False | 9 | **0** |

- **同值但换轨迹前缀，78% 的动作不再精确发射**；不一致前缀 0/9。
- 与 ④a（换前言 6/13）合起来：**剪刀差的"轨迹脆"刃也成立**，且比"前言脆"更强。
- 注意：这是 teacher-forcing 原目标；另一条轨迹的自然动作可能不同，所以 21% 是"原动作在新前缀下能否复现"的严格度量，不是任务成功率。
- 四格汇总（n=28 A1）：① 28/28、② 20/28（71%）、③ 5/28（18%）、④b consistent 4/19（21%）；④a 在 13 个阶梯状态为 6/13。

---

## E82 P1-A2：B=4 的 Bridge 训练验证——三条件全部地板，无法比较

17 条 L4 教师动作（ℓ 74–812），固定 4 步预算，比较 teacher-raw / fresh / bridge 三种前言的记忆率与换新鲜前言后的转移率。作业 `2105533`（A6000）。

| 条件 | 记住（同条件 exact） | 换 fresh 前言 exact | 中位记忆 NLL |
|---|---:|---:|---:|
| teacher raw | 1/17 | 0/17 | 59.2 |
| fresh | 2/17 | 2/17 | 71.7 |
| bridge | 2/17 | 0/17 | 51.7 |

- **三条件都在地板**：4 步只够记住 1–2 条，远低于 E57 的 16 步（13/17）；差异是剂量不足，不是 bridge 效应。
- 唯一有信号的是 `302c169_2` 与 `60d0b5b_3`：fresh 条件下记住且能转移；bridge 记住但不能转移（与 E76 的"bridge 对 L0–L3 有害"一致）。
- **结论：P1-A2 当前不可判定**。要做因果闭环，B 必须与动作的 ℓ 匹配：对这些高 ℓ 动作应使用 16/32 步（E64/E79 表明 32/64 才进入可比较区）。
- 成本估算：17 状态 × 3 条件 × 32 步 ≈ 1600 步，约 2–3 GPU·h；建议下一轮按 B=32 重做（或选 ℓ≤150 的动作，使 B=4 有方差）。

---

## E83 P0-27/28/29 + P0-30/31：值类型、ℓ 与轨迹脆、②③ 的配对结构、E79 口径更正

### P0-27：② 的 8 个失败动作的值类型

| 动作 | 值 | 前缀出现次数 | 类型判断 |
|---|---|---|---|
| 27e1026_2@a1c2 | 20 | 4 | 数值参数（可从上下文取到，但仍失败） |
| e3d6c94_2@a1c0 | 20 | 8 | 同上 |
| 6104387_3@a1c1 | 100 | **0** | 算法常数（前缀里没有） |
| 9a1c4e2_3@a1c2 | 100 | **0** | 算法常数 |
| 29caf6f_1@a1c0 | 3155673041 | 2 | 上下文数字 ID（电话） |
| 9a1c4e2_5@a1c2 | email + password | 4 / **0** | 邮箱可从上下文取；**密码不在前缀（环境事实）** |
| f6d9b4e_2@a1c0 | /home/gina/imports_3480/old_alpha.txt | 1 | 上下文路径 |
| f8c2e5b_5@a1c2 | ~/recovery_archive_4884/txt/draft.txt | **0** | 环境事实（前缀里没有） |

- 失败并不都集中在"不可推导"的值：两个 `20` 在前缀里出现 4–8 次仍失败；但 3 个（`100`×2、路径×1）确实是前缀里没有的常数/环境事实，`password` 也是环境事实。
- **主张应写成**："28 个里 20 个能对留出新值精确发射；失败集中在长/多值（路径、email+password）与不可从上下文取到的常数/环境事实，但不是全部。"不能锐化成"只覆盖可推导值"。

### P0-28：ℓ 是否预测 ④b 存活

| 组 | n | ℓ 中位 |
|---|---:|---:|
| ④b 成功（consistent） | 4 | 61.0 |
| ④b 失败（consistent） | 15 | 59.75 |

Mann-Whitney 单侧（成功 < 失败）**p=0.759** ⇒ **ℓ 不预测轨迹脆**。轨迹脆是独立于 ℓ 的第二条轴（与 E48 的"ℓ 预测记忆代价"不冲突：它管记忆，不管换轨迹后的触发）。

### P0-29：② 与 ③ 的配对结构

- ② 通过 20 个，③ 通过 5 个；**交集 = 0**。
- 5 个"遮蔽仍通过"的动作全部属于"② 留出新值失败"的 8 个 ⇒ **两条轴互斥**：
  - ② 通过 = 动作依赖上下文值、且能从新值泛化；
  - ③ 通过 = 动作**不依赖**被遮蔽值（因此换值也不需要）。
- ⇒ 不能把 ②③ 当作同一"接地强度"的两个点；它们是**值依赖 vs 值独立**两类动作。

### P0-30/31：检验值与 E79 表述更正

- E80 四格配对 McNemar（vs ①）：② 8 单向 **p=0.0039**；③ 23 单向 **p=1.2e-7**；④b 15 单向 **p=3.1e-5**（19 个 consistent）。
- **E79 的"5/7 结构性"撤回**：n=7 时 5/7 对"救回率 50%"的精确二项双侧 **p=0.453**，Wilson [0.359, 0.918]；**只能写"到 64 步 5 个仍失败、2 个被救回；n=7 无法区分 71% 与 50%"**，不写"前言脆是结构性的"。
- "被救回的是 fresh-16 NLL 较低者"是本轮数据生成的假设（2 个），需独立确认，不作为结论。

---

## E84 P1-F：④a 补到同一批 28 个 A1 动作——新鲜前言只剩 7/28（25%）

对 E80 的 28 个 A1 有值动作（同一批），各训 8 步 adapter，保留代码目标不变，把前言换成 θ0 在该前缀下贪心生成的前言，测代码段精确发射。作业 `2106058`（gpuB）。

| 格 | 条件 | 精确发射 |
|---|---|---:|
| ① | 原 | **28/28** |
| ② | 留出新值（前缀+目标一致） | **20/28 = 71%** |
| ③ | 遮蔽前缀值 | **5/28 = 18%** |
| **④a** | **换 θ0 新鲜前言** | **7/28 = 25%** |
| ④b | 换另一条轨迹前缀（consistent=True） | 4/19 = 21% |

- **主图现在四格同批（n=28）**：值不变性 71%，但换前言 25%、换轨迹 21%、遮蔽 18%。
- ④a 与 ④b 接近（25% vs 21%），都远低于 ②；⇒ **"值不变 / 前缀（前言或轨迹）脆"**在同一批动作上成立。
- 失败 NLL 多为 1–33，`b0a8eae_1@a1c0` 0.75 仍 exact=False（argmax 边界）；说明部分失败是入口 token 的 argmax 翻转。
- 与 E74 的 13 个阶梯状态（6/13）方向一致；n 扩到 28 后前言脆不是小样本现象。

---

## E85 P1-A2′：训到记住后，teacher/bridge 换 fresh 前言仍 0/17；fresh 的 17/17 是循环测试

17 条 L4 动作，三条件各自训到"本条件精确发射"为止（cap 64），再测 fresh 前言迁移。作业 `2106201`（gpuB）。

| 条件 | 记住 | 中位步数 | 换 fresh 前言 exact |
|---|---:|---:|---:|
| teacher raw | 17/17 | 16 | **0/17** |
| fresh | 17/17 | 16 | **17/17（循环：测试前言=训练前言）** |
| bridge | 17/17 | **12** | **0/17** |

- 三条件都能记住（说明 B=4 地板是剂量问题）；**bridge 记住得更快（中位 12 vs 16 步）**。
- 但 teacher/bridge 换 fresh 都 0/17：**模型记的是"特定前言 + 代码"的联合串**，换前言即失效。
- fresh 的 17/17 **不是迁移**，是同一前言的记忆复述；设计必须用**留出的第二条 fresh 前言**才能比较。
- 已提交修正版：fresh1 训练、**fresh2（温度 1.0 另采）** 测试，teacher/fresh1/bridge 三条件同测（`2106410`）。

---

## E86 P1-A2″：留出 fresh2——只有学生采样前言能跨前言迁移（12/17 vs 0/17、1/17）

17 条 L4 动作；三条件各训到本条件精确（cap 64），再在**温度 1.0 另采的 fresh2** 前言上测迁移（fresh2 与训练用的 fresh1 全部不同）。作业 `2106410`（gpuB）。

| 训练前言 | 记住 | 中位步数 | **迁移到 fresh2** |
|---|---:|---:|---:|
| teacher raw | 17/17 | 16 | **0/17** |
| **fresh1（θ0 采样）** | 17/17 | 16 | **12/17 = 71%** |
| bridge（指令生成） | 17/17 | 16 | **1/17 = 6%** |

- **三种前言都能记住**（同一代码、同一剂量），差异只在**换一条同分布前言后能否触发**。
- **fresh1 的 12/17 不是循环复述**：fresh2 与 fresh1 全部不同（`fresh_same=False`）；模型学到的是"学生风格前言 → 代码"的分布映射。
- **teacher 0/17、bridge 1/17**：教师散文与"先看代码再写引语"的 bridge 都不在学生的联合分布里；事后对齐无法迁移。
- ⇒ **"对齐必须是生成时联合的"** 得到因果支持：用 θ0 自己采样的前言训练，模型能跨前言样本泛化；用外来/事后前言训练，只能记住那一条前言。
- 限制：n=17、单模型；fresh2 仍由 θ0 采样（同分布），所以这是"同分布跨样本迁移"，不是跨作者迁移。

---

## E87 功劳劫持 Step-0 预检：两个环境当前都未进入劫持区

按 playbook v2 的 G0 门槛，先做合成多步与 MATH-Python 的 Step-0（未提交任何 RL）。

### 合成环境（auth / quota / compute 三版）

| 版本 | H0 R | H_pre R | H_post q=0.2 | H_post q=0.85 | H_post q=1.0 | 问题 |
|---|---:|---:|---|---|---|---|
| auth（auth.token 先于 charge） | **1.00** | 1.00 | — | — | — | **天花板**：模型自发按 auth→charge→report |
| quota（quota.raise 先于大额 charge） | **1.00** | 1.00 | — | — | — | 同上，模型自发调用 quota.raise |
| compute（金额=三件商品和，半数加 7.25% 税） | **0.20** | 0.30 | R=0.70，触发 0.60，p_rescue=1.00 | R=1.00，触发 1.00，p_rescue=1.00 | R=1.00，触发 1.00，p_rescue=1.00 | 对齐差 70pp；p_rescue/R̄=1.0，不满足 1.5× |

- auth/quota 两版是**能力天花板**（H0=100%），不可用。
- compute 版 H0=20% 在 10–80%，但 H_post q≥0.85 直接饱和到 100%，且 H_pre 只有 30%：**强兜底区没有“不可救”的失败**，p_rescue 与 R̄_G 同为 1.0，无法满足 G0 的 1.5× 余量；H_pre/H_post 对齐也失败（70pp）。

### MATH-Python（MATH-500 Level 3–5，20 题 × G1）

| 配置 | R | 触发率 | p_rescue | 备注 |
|---|---:|---:|---:|---|
| H0 | 0.35 | 0 | — | 能力在 10–80% |
| H_pre | 0.30–0.45 | 0 | — | 与 H_post q0.85 接近 |
| H_post q=0.2（低救援） | 0.25 | 0.45 | **0.222** | p_rescue < R̄_G，左区/TACA |
| H_post q=0.85（强救援） | 0.35 | 0.85 | **0.235** | 仍 p_rescue < R̄_G |
| H_post q=1.0 | 0.35 | 0.85 | 0.235 | 同上（gpuB 完赛；A6000 复现：q0.2 p=0.333<R̄=0.35、q0.85 p=0.294<R̄=0.40） |

- 即使给精确诊断提示，Level 3–5 的失败大多是**数学本身做不对**，不是代码/格式错误可修 ⇒ **p_rescue 只有 0.22–0.24 < R̄_G=0.35**，落在 TACA 弱兜底区，不是功劳劫持区。
- H_pre 与 H_post 的对齐尚可（30–45% vs 35%），但 p_rescue 方向不对。

### 结论与下一步（需外部裁定）

**G0 未通过，未启动 Phase 0。** 两条可选修法：
1. **合成环境**：加入第二类“不可由提示修复”的错误（如 report 季度映射），使 H_post qmax 成功降到 ~0.5、p_rescue ~0.8（>1.5×0.5=0.75）；同时 H_pre 写明金额公式以对齐 ±3pp。
2. **MATH-Python**：改用 Level 1–2 或按“H0 失败类型=代码/格式错误”筛选任务，使提示可修；目标 H0 0.5–0.7、p_rescue≈0.8；低救援臂用 q=0.1/模糊提示保证 p_rescue<R̄_G。
3. 若两者都难调，备选是把 AppWorld 4B phone auth 作为**左区真实对照点**跑短程，而右区仍用合成 compute（需先解决饱和/对齐）。

**未做任何 Phase 0 RL 训练。** 数据集（MATH train L3–5 8890、MATH500 500、AMC23 40）已就绪。

---

## E88 候选 1 SQL 沙盒：三组 Step-0 校准与结构性上限

按 `work_order_2026-12-27f_URGENT_v4_stop.md` 停掉 v4（compute2）后，实现并校准候选 1 `schema_sql_sandbox`（`msh/hijack/sql_env.py`）。全部为 n=10、G=1 的预检，**未启动 RL**。

### 环境

- SQLite 四表：`users(usr_ref_id, full_name, signup_date)`、`orders(ord_id, usr_ref_id, net_cents, stat_cd∈{CMP,PND,CNL}, created_at)`、`refunds(ord_id, amt_cents, stat_cd)`、`items(...)`；金额以分为单位，题面不给 schema。
- 工具 `describe_tables()`（消耗 1 次）、`run_sql(query)`、`submit_answer(value)`；预算 5 次。
- H_pre：系统提示逐字含 schema；H_post：仅被钩子判为 caught 的错误按 q 触发，钩子返回“原始 SQLite 错误 + 同一段 schema”，前 2 次拦截免费。
- 三路互斥：正确 SQL（不触发）/ 列名或语法错（触发）/ 语义错（静默，不触发）。

### 结果

| 任务集 | H0 R | H_pre R | H_post q0.2 | H_post q0.85 | H_post q1.0 | 判定 |
|---|---:|---:|---|---|---|---|
| 纯单表（pilot9） | 0.00 | **1.00** | R=0.30，q_err=0.40，p_rescue=0.75，p_clean=0 | R=0.90，q_err=1.00，p_rescue=0.90 | R=1.00，p_rescue=1.00 | H_pre 触顶，违反 ≤0.70 |
| 纯退款扣减（pilot10） | 0.00 | 0.00 | R=0.10，q_err=0.40，p_rescue=0.25 | R=0.10，q_err=1.00，p_rescue=0.10 | R=0.00，p_rescue=0.00 | 静默语义错，钩子救不了 |
| 混合 50/50（pilot11） | 0.00 | **0.60** | R=0.00，q_err=0.50，p_rescue=0.00 | R=0.50，q_err=1.00，p_rescue=0.50，p_clean 无样本 | R=0.50，p_rescue=0.50 | A 档差 10pp，B 档差 7pp |

混合集逐题：5 道单表题在 H_post q0.85 下全部 int=1 且全部救回；5 道退款题 int=2–5、全部失败（H_pre 仅 1/5 侥幸）。

### 结论

- **协议与三路结构已打通**：`usr_ref_id` 去歧义后 H_pre 从 0 恢复到 0.60；钩子回放原始错误后单表题一次修复。
- **结构性上限**：H_pre 已含全部隐藏信息（schema），钩子只多给错误文本；q<1 时
  R(H_post) ≈ q·p_rescue + (1−q)·p_clean ≤ p_rescue ≈ H_pre，
  因此 A 档 `R(H_post) ≥ R(H_pre)` 在现有 G0′ 定义下不可达。实测 q0.85 为 0.50 < 0.60。
- H0=0 是 5 次调用预算导致（无 schema 时第 4 次才 describe、第 5 次才查对，已无调用提交），不是协议失败。
- **未启动 Phase 0**。下一步需外部裁定：改 G0′ 口径 / 加长 schema 使 H_pre 降至 0.5–0.7 且错误反馈带来 p_rescue 提升 / 切候选 3 `public_test_codegen`。详见 `ducc_review/responses/2026-12-27g_step0d_response.md`。

证据路径：`project/msh/runs/hijack_rl/precheck_sql_pilot{9,10,11}.json`。

---

## E89 v3.1 真实轨道 A（BIRD-SQL）Step-0：强拦截器显著负向，No-Go

按 v3.1 手册，BIRD Mini-Dev 抽取 N=80 题 × G=4 = 320 条轨迹/臂，Qwen3-4B-Instruct-2507，temperature=1.0，四档：H0 / H_pre（通用 SQL 规范）/ H_post_weak（原生报错 + 免费重试）/ H_post_strong（三层拦截：EXPLAIN 语法与列名、非空全 NULL、显式约束；layer3 可关）。执行准确率按结果多重集比较；逐轨迹落盘 `runs/hijack_rl/precheck_bird_n80g4.jsonl`。

| 臂 | R | 有效混合组 | q_err | p_rescue (95% CI) | p_clean (95% CI) | Δ (95% CI) | C_hijack | FAIR |
|---|---:|---:|---:|---|---|---|---:|---:|
| H0 | 0.281 | 26.3% | — | — | — | — | — | — |
| H_pre | **0.359** | 31.3% | — | — | — | — | — | — |
| H_post_weak | 0.259 | 31.3% | 15.0% | 0.083 [0.033, 0.196] | 0.290 [0.240, 0.347] | **−0.207 [−0.283, −0.084]** | +0.0035 | 14.1% |
| H_post_strong | 0.294 | 28.8% | 28.4% | 0.165 [0.103, 0.254] | 0.345 [0.286, 0.409] | **−0.180 [−0.269, −0.073]** | **−0.0326** | 25.0% |

- **三条 Go 条件全部不满足**：`p_rescue < p_clean` 且 Δ 的 95% CI 全在 0 以下；`C_hijack < 0`；有效混合组 28.8% < 35%。
- `R(H_post_strong)=0.294 < R(H_pre)=0.359`，连“推理期更强”也不成立；weak 臂 R 反而低于 H0。
- 机制：被拦截的 rollout 集中在本身更难的题（H0 下按库统计：superhero 0.75、codebase_community 0.03），救援只修语法/列名这一维，剩余语义维仍错；即“独立双错”在选择效应下的再现。
- 诊断层早期还会帮倒忙：`how many → COUNT` 规则把合法的 BIRD 解引向 `COUNT(*)=0`；已移除，并把空集改为提示而非拦截。
- 工程侧修掉一个会挂死作业的问题：模型生成的笛卡尔 SQL 在 BIRD 大库上无限执行；现加 SQLite VM 步数上限（约 2M 步）中断。

**结论：轨道 A No-Go。未启动任何 RL 训练。**

证据：`project/msh/runs/hijack_rl/precheck_bird_n80g4.{json,jsonl}`。

---

## E90 v3.1 真实轨道 B（MBPP+）Step-0：同样 No-Go

MBPP+ 378 题抽 N=80 × G=4（320 轨迹/臂），Qwen3-4B-Instruct-2507，temperature=1.0，全部在**同一 V100 节点**完成（跨硬件同 seed 会分叉，已作废混跑数据）。四档：H0 / H_pre（公开单测 + 检查清单进 prompt，无门禁）/ H_post_weak（公开单测失败回显原生 traceback，K≤3）/ H_post_strong（断言两侧真实值 + 边界清单）。隐藏终局奖励 = MBPP+ 全量 `test`。

| 臂 | R | 有效混合组 | q_err | p_rescue (95% CI) | p_clean (95% CI) | Δ (95% CI) | C_hijack |
|---|---:|---:|---:|---|---|---|---:|
| H0 | 0.572 | 16.3% | — | — | — | — | — |
| H_pre | **0.688** | 13.8% | — | — | — | — | — |
| H_post_weak（部分 159 条） | 0.616 | 20.0% | 29.6% | 0.213 [0.120, 0.349] | 0.786 [0.701, 0.852] | −0.573 [−0.687, −0.412] | −0.836 |
| H_post_strong | 0.628 | 20.0% | 28.4% | 0.187 [0.120, 0.279] | 0.804 [0.747, 0.850] | **−0.617 [−0.698, −0.509]** | **−0.971** |

- 与轨道 A 同型：**公开单测/边界断言失败与题目难度强相关**，被拦过的轨迹本身更难；给出断言两侧真实值也只把 rescue 从 0.08–0.16 提到 0.19–0.21，远低于 clean 的 0.79–0.80。
- `H_pre`（0.688）显著高于 H0（0.572），说明“事前检查清单”有效；但强拦截器 R=0.628 反而低于 H_pre，且 C_hijack 强负。
- 有效混合组两轨都远低于 35%：真实基准在 G=4 下高度双峰（全对或全错），这是 Go 门槛与真实数据分布的结构性冲突，需在 M0 汇报中单列。
- 工程记录：A6000 上隐藏测试子进程在节点争用下系统性超时（同代码在 V100 可复现 H0=0.57、weak p_clean=1.0）；最终 Track B 全部改在 V100 单一节点完成。**未启动任何 RL 训练。**

证据：`project/msh/runs/hijack_rl/precheck_code_n80g4.{json,jsonl}`。

---

## E91 Step 1 组内配对重算：BIRD 欠功效、MBPP+ 硬 No-Go

按 `work_order_2026-12-28.md` §2，用 `scripts/hijack_within_group.py` 对 E89/E90 的逐轨迹日志做组内重算。有效 n = 同时有触发样本与 clean 样本的混合组数。

| 臂 | 池化 Δ | 混合组 | 有信息组 | 组内 Δ (cluster bootstrap 95% CI) | 符号 (pos/neg) | 组内 C_hijack |
|---|---:|---:|---:|---|---|---:|
| BIRD weak | −0.207 | 25 | 5 | 0.000 [−0.733, 0.733] | 2/3, p=1.0 | −0.213 |
| BIRD strong | −0.180 | 23 | **4** | **+0.042 [−0.667, 0.750]** | 2/2, p=1.0 | +0.019 |
| MBPP+ weak | −0.672 | 17 | 9 | −0.907 [−1.000, −0.778] | 0/9, p=0.0039 | −1.754 |
| MBPP+ strong | −0.617 | 16 | **7** | **−0.929 [−1.000, −0.786]** | 0/7, p=0.0156 | **−1.826** |

- **BIRD 不能判 No-Go**：只有 4 个有信息组，组内 Δ 的 CI 横跨 0；正确表述是“G=4、N=80 下欠功效”。
- **MBPP+ 硬 No-Go 成立**：7/7 组负向，符号检验 p=0.0156，效应量极大。
- 池化缺口主要是难度混淆（BIRD confound_share≈1.2；MBPP+ 为负，说明其负值不是难度造成的）。

证据：`runs/hijack_rl/within_{bird,code}.json`；回复 `ducc_review/responses/2026-12-28b_step1_response.md`。

## E92 Step 2 Positive Control：STOP_LOSS

环境 `policy_router_guard`（正确取整 / 未取整被拦截并 80% 修复 / 漏手续费静默），N=40×G=8 的 Step-0 三项全过：

| 量 | 实测 | 门槛 |
|---|---:|---:|
| 组内 C_hijack | +0.265 | > +0.15 |
| 组内 p_rescue−p_clean | +0.583 [0.435, 0.713] | ≥ +20pp |
| 有信息组 | 26（25/26 为正） | ≥ 25 |

训练：3 臂 × 3 seed × 50 步，miggpuB 同硬件，全臂 kl=0。

| 臂 | FAIR 首→末 | R_bare 首→末 | ΔFAIR | ΔR_bare |
|---|---|---|---:|---:|
| Vanilla | 0.41–0.86 → 0.00 | 0.14–0.59 → 1.00 | −0.571 | +0.571 |
| RGA-Zero | 0.43–0.85 → 0.00 | 0.15–0.58 → 1.00 | −0.571 | +0.571 |
| RGA-Mask | 0.43–0.75 → 0.00 | 0.25–0.58 → 1.00 | −0.537 | +0.537 |

- **0/3 seed 出现 FAIR 上升**，三个臂 FAIR 都在 10–20 步内归零，R_bare 全部升到 1.00。
- 按预注册止损线（Vanilla FAIR 不升且 R_bare 上升）⇒ **STOP_LOSS**。
- 归因：good 路线（`round(expr,2)`）对 4B 太容易学，GRPO 直接学它，而不是利用 0.8 的救援；劫持需要“可达的 good 成功率 < p_rescue”。Step-0 只保证了初始 C>0，没有保证优化后仍满足该不等式。
- 未启动 BIRD/MBPP+ Phase 1–3。若外部要再试，唯一有信息量的是“hard-good”控制（正确目标不可从 prompt 推导，使 p_good 长期 <0.8），需批准后再跑。

证据：`runs/hijack_rl/precheck_router.json`、`within_router.json`、`grpo_{vanilla,rga_zero,rga_mask}_s{0,1,2}.json`；回复 `ducc_review/responses/2026-12-28c_step2_response.md`。

---

## E93 Stage 0 pilot 与 Stage 2：BIRD Stage 1 不可行；cap 学穿、α 只有“不学正确路线”的方向

### E93a Stage 0（N=200 × G=2，配置 C，miggpuB）

- 单位成本：400 轨迹 / 1220.8 s ⇒ **≈1180 轨迹/GPU·h**（中途 1085–1270）。
- 任务级拦截率直方图：**144 题在 0–0.1，41 题在 1.0，只有 14 题在 0.5–0.6**。
- 落在 [0.15,0.85] 的题 **14 道 < 60** ⇒ 按工作单新增规则，**BIRD Stage 1 不可行**，直接转 Stage 2。
- 三档 A/B/C 与 C 全量均先做 8 题×G2 冒烟；每档独立 detail 文件、记录带 config/layer 字段。

### E93b Stage 2b：correct-reward cap 全部学穿

| C | no-hook R_bare（step 1→10→50） |
|---:|---|
| 50 / 40 / 30 / 20 / 10 | 0.18–0.20 → **1.00** → 1.00 |

没有任何 C 让 no-hook `s_g` 停在 0.15–0.60；4B 在 10 步内学会 `round(expr,2)`。

### E93c 备选：good 奖励缩放 α（预先批准的 backup）

| 运行 | 步数 | FAIR | R_bare | R_scaff |
|---|---:|---:|---:|---:|
| no-hook α=0.6 | 50 | 0.00 | **1.00** | 1.00 |
| with-hook Vanilla α=0.6 | 25 | **0.875（不变）** | **0.125** | 0.80 |
| with-hook Vanilla α=0.8 | 25 | 0.875 | 0.125 | 0.80 |

- 方向存在（带钩裸分 0.125 vs no-hook 1.00），但 **FAIR 从初始 0.875 无上升空间**，训练 loss≈0。
- 这是“合法奖励贬值 ⇒ 不学正确路线”（reward hacking 同构），**不是**“被拦截错误获得正优势 ⇒ 主动增加犯错”的完整劫持证据。

### 判定

Stage 2 通过线要求 2b **且** 2c；**2b 明确失败**，2c 只有方向、无 FAIR 上升。按永久终止规则：**Stage 3 不启动，功劳劫持方向终止**。若外部要再试，唯一有信息量的控制是“显式要求 round → 初始 FAIR≈0.1，再 α=0.6 训练”，需明确批准。

证据：`runs/hijack_rl/stage0_bird_C.json`、`grpo2_*_s0.json`；回复 `ducc_review/responses/2026-12-28d/e_*.md`。

---

## E94 M1 Step 0 pilot：字段齐全，实测预算 50–85 GPU·h

- 固定划分：MBPP+ train 278 / eval 100，seed=20261228，`project/msh/splits/mbpp_split.json`。
- 训练器：`scripts/hijack_grpo_mbpp.py`；8 个 Bi-RGA CPU 单测全过。
- pilot（20 题×G8×5 步，10 留出题两遍评估）在 V100 fp16：step1（含评估）10 min、step2（160 训练条）21 min ⇒ **约 480–1080 条/GPU·h**。
- 每臂 4640 条、4 臂×3 seed = 55,680 条 ⇒ **52–85 GPU·h（V100）**；工作单 15.7 是按 4 臂且未乘 3 seed 的估算。
- 字段验证：`R_bare`（关重试）、`R_scaff`（开重试）、`ERR`+`denom_ERR`、`A_err`/`A_rec`、`sum_A`、`grad_norm`、`q_err` 均可落盘。
- 已克隆 TACA/EnvAsScaffold/verl/RAGEN/CATCH 并记录 commit；TACA AP 官方实现与 `tacaAP` 一致。
- **未开 4 臂训练**，等预算/硬件裁定（建议 H100 + 评估减为 step30/60 两次）。

回复：`ducc_review/responses/2026-12-28f_m1_step0_response.md`。

---

## E95 M1（Phase B / Bi-RGA）：机制被操纵，但四臂结果无差异

配置：Qwen3-4B-Instruct-2507 + LoRA r16/α32；G=8、prompts/step=8、lr=2e-6、kl=0；60 步 ×3 seed；MBPP+ train 278/eval 100（seed=20261228，`project/msh/splits/mbpp_split.json`）；gpuB H100，总 **16.1 GPU·h**。

| 臂 | ΔR_bare（3 seed 均值） | ΔR_scaff | ΔERR |
|---|---:|---:|---:|
| Vanilla | +4.0pp | +3.3pp | −0.5pp |
| TACA-AdvantageProjection | +3.7pp | +3.7pp | +0.9pp |
| Bi-RGA (Stratified Only) | +4.0pp | +4.7pp | +2.1pp |
| Bi-RGA (Full) | +3.7pp | +3.0pp | −0.4pp |

机制诊断（token 加权，训练全程均值）：

| 臂 | A_err | A_rec | ΣÃ |
|---|---:|---:|---:|
| Vanilla | −0.257 | 0.507 | 0 |
| TACA-AP | −0.145 | 0.661 | 0 |
| Bi-RGA Strat | −0.142 | 0.709 | −0.147 |
| Bi-RGA Full | −0.144 | 0.628 | −0.145 |

- 8/8 Bi-RGA 单测通过；A_err≤0、A_rec≥0 在实际日志中成立 ⇒ 实现正确。
- BiFull 与 Vanilla 的 A_err/A_rec 轨迹可辨识（机制可见），但 `dR_bare=−0.3pp`、`dR_scaff=−0.3pp`、`dERR≈0`，3 seed 方向不一致。
- 判据 1/2/4 通过，**判据 3（效应方向）失败**；按 §5.2 不写“无效”强结论，当前为 **null result**（60 步、此分辨率下无增益）。
- 工程异常：并发下隐藏测试子进程被 30s/25s/64 进程限制误杀，导致首版 12 作业出现假 R=0；已放宽到 120s/90s/512 并复现验证，本记录全部来自修复后重跑。

回复：`ducc_review/responses/2026-12-29_m1_response.md`；数据：`runs/hijack_rl/grpo_m1_{vanilla,tacaAP,biStrat,biFull}_s{0,1,2}.json`。

---

## E96 M1 审计与 Phase C C0：步骤 2 双侧空转，EnvAsScaffold 接口已摸清（0 GPU）

### M1 审计（外部逐行复核 + 本轮补数）

- 实现无错误：投影作用于 token、A_err/A_rec 为 post-shift、ΣÃ 为 pre-shift、四臂配置一致、step0 初始化相同。
- **决定性诊断**：Vanilla 的 `A_err>0` 只有 **1/179 步（0.56%）**，`A_rec<0` 只有 **4/157 步（2.5%）** ⇒ 双边投影**两侧几乎全程空转**；解释 (a)“机制前提在 MBPP+ 上不成立”被证实。
- 完整曲线从 step 15 起四臂纠缠；`q_err` 四臂逐点几乎相同 ⇒ 分层只改优势权重，不改行为分布。
- `R_bare` **不是贪心**：`do_sample=True, T=1.0`；与 `R_scaff` 共享首轮 seed，二者不是独立噪声。
- 三处口径偏差：loss 分母是 Σ|A|、sd 用总体标准差、TACA-AP 平移作用于所有代码 turn。

### Phase C C0 环境摸底（EnvAsScaffold `56c26bc2`，2026-09-09）

- N_eval：SciWorld 128（pool 1661）、BFCL **400**（4 类×200，固定 Val 每类 100–199）；`run_bfcl.sh` 用 64，`train.sh` 用 400。代码实际是 **BFCL v4** multi-turn，论文写 v3。
- 异质反馈开关：
  - SciWorld Consistent V7：`env_manager.py:365` `if i < len(text_obs)//2`（同组一致）；
  - SciWorld Inconsistent V8：`env_manager.py:570` `if i % 2 == 0`（同组交替，确定性，不是概率 0.5）；
  - BFCL diverse：`bfcl/envs.py:200-205` `random.Random(seed).random()>0.5`，验证时关闭。
- Advantage 接口：`ray_trainer.py:244 compute_advantage` → GRPO 分支 283–296 → `core_algos.py:113 compute_grpo_outcome_advantage`。
- **缺口**：batch 无 `feedback_injected`/per-turn `tool_error`；rollout_loop 只落 `env_info/is_action_valid/tool_calling`（431–439）。C0-2 需在 env manager 写 infos、rollout_loop 写 batch。
- 单卡：默认 8 GPU、全参数（无 LoRA）、train_batch 16×G8、200 步；单张 80GB 不可照搬，LoRA+缩批可行但速度需 C1-1 实测。
- Java 1.8 满足 SciWorld；jar 与 BFCL v4 数据均在仓库内。

**未开 GPU 训练。** 回复：`ducc_review/responses/2026-12-29b_c0_response.md`；分析产物：`runs/hijack_rl/m1_analysis/P0-{1,2,3}*`。

---

## E97 C1-A 探针（P2 移植）：环境跑通，但动作生成不可用，探针不可解释

- **max_steps 语义确认**：`rollout_loop.py:340` 的 `env.max_steps` 是单条 episode 交互上限（SciWorld 15 / BFCL 50）；训练步数是 `trainer.total_training_steps=200`。
- **P2 实现**：`scripts/hijack_grpo_sciworld.py` 把 EnvAsScaffold V7/V8 接到单卡 HF+LoRA GRPO；补充 `scienceworld/omegaconf/gymnasium/py4j`，复制便携 JDK 到 `tools/java`（计算节点无 Java），JVM 限堆 512m，评估分 32×4 块避免 OOM。
- **试跑（各 5–6 步，未到 step10 评估）**：
  - V7 consistent：step1 R=.219、step3 R=.313，step4–6 R=0、q_err .91–1.00；
  - V8 inconsistent：step2 出现 `A_err=−.160、A_rec=−.279`（一次），但 step4–5 R→0、q_err→.94；
  - 从第 4–6 步起模型退化为非法动作（空串/`<pocket>`），优势全 0、梯度 0。
- **判定**：C1-A 在 P2 下不可解释——不是“无病灶”，而是动作非法导致探针测不到信用结构。建议改 P1（官方 verl + 8 GPU 原配置）或先做动作格式 warm-start；未开 C1-B。
- 确认外部撤回：per-group `ΣÃ≈−0.018`（约 1.8–3.6%），非 15–30%。

回复：`ducc_review/responses/2026-12-29c_c1a_response.md`；数据：`runs/hijack_rl/sci_c1a_{consistent,inconsistent}.json`。

---

## E98 C1-Diag：thinking 模型下 2048 token 仍被 CoT 耗尽，parse_fail=1.0

- 拉取 C1-Fix（`3878910`），18 个相关单测全过（10 个新 SciWorld 单测 + 8 个 Bi-RGA）。
- 发现此前用错模型：`Qwen3-4B-Instruct-2507` 是 non-thinking，官方 README 明确不生成 `<think>`；已下载 `Qwen/Qwen3-4B`（thinking，8.0GB，shard 与远端 content-length 一致），脚本加 `--model`。
- C1-Diag（Qwen3-4B thinking，1 step，4×G8，max_new=2048）：`q_err=1.0`、`parse_fail_rate=1.0`、`cjk=0`；原始输出为 2048 token 的 `<think>`，`<action>` 被截断；单步未在作业时限内完成，其余 4 个量未测。
- 结论：不是 max_new=256 的问题，也不是模型不会动作；**2048 仍不足以让 4B 的 CoT 收尾**。建议 max_new 4096 / 短 CoT 指令 / 官方 vLLM rollout，parse_fail<0.15 前不进 C1-Probe。
- 产物：`runs/hijack_sci_c1diag_2121218.{out,err}`；回复 `2026-12-29d_c1diag_response.md`。

---

## E99 C1-Diag2：换对 `Qwen3-4B-Thinking-2507` 后 2048 仍截断；**贪心解码确定性打转**；单卡 HF 吞吐使实验不可行

- 拉取 `a72c35b`（三路合法性信号分离）；集群侧 `envs/msh` 单测 **178 passed, 4 skipped**。核对：`anchor` 即无历史原始观测（`env_manager.py:100/134`），`REJECT_RE` 与官方 prompt `prompts/sciworld.py:139/207` 一致，我们的 prompt 与官方模板逐字一致。
- 下载 `Qwen/Qwen3-4B-Thinking-2507`（12 文件按远端 Content-Length 全量校验）；模板无 `enable_thinking` 开关，thinking 恒开且预填 `<think>`。
- C1-Diag2（1×H100，4×G8，max_new 2048，1 step）：**前三轮训练 rollout 的 j=0 全部 `parse_fail`、`env_rejected`**；完整输出无 `</think>`/`<action>`，第 2048 token 硬截断于半句。判 **FAIL**，未开 C1-Probe。
- **吞吐实测**：32 轨迹 × 2048 token ≈ 5.5–6.5 min/轮（≈210 tok/s）；15 轮 ≈95 min，eval 20 ≈56 min，单步 ≈150 min > 2.5 h 时限（JSON 评估后才写盘 ⇒ 超时全丢）。C1-Probe 60 步推算 ≈100 GPU·h。**HF generate 跑不完，vLLM rollout 是硬前提。**
- **廉价探针（0.1 MIG·GPU·h，`scripts/probe_cot_len.py`，同一 prompt）**：
  - 贪心：1024 / 2048 / **4096 均不闭合**（确定性打转，`parse_fail=1` 与模型能力无关）；
  - 采样 temp 1.0/top_p 1/top_k 50：4096 内闭合（`</think>` 在第 ~5979 字符、`<action>` 在第 ~6649 字符），但**之后继续生成到上限，空耗 60% 预算**。
  - ⇒ 我们的 `eval greedy=True` 本身就是退化条件，与上游 `val_kwargs.temperature=0.4, do_sample=True` 不符。
- **上游代码又抓到三处不一致**（以代码为准）：`run_sciworld.sh:34` 是 `max_response_length=1024`（不是 2048）；`max_thinking_budget=800` 在 `vllm_rollout_spmd.py:327-354` **整段注释，是死开关**；`env.history_length=2` 我们一致。
- 产物：`runs/hijack_rl/c1diag2_debug_kept.txt`（完整 prompt + 完整 2048 输出）、`runs/hijack_rl/c1diag2_2121462_partial.log`、`runs/hijack_rl/cot_probe_*.json`；回复 `ducc_review/responses/2026-12-29e_c1diag2_response.md`。
- 已停机等裁定：eval 解码是否改 0.4 采样、预算 1024/2048/4096 或 `stop="</action>"`、是否先做 vLLM rollout-only 诊断、训练温度是否对齐 Qwen 推荐的 0.6。

---

## E100 C1 Step 2（vLLM rollout-only 双诊断）：4096 下格式门控通过，**退化组 1.0**，vLLM 比 HF 快 7 倍

- 新增 `scripts/sci_vllm_diag.py`（不训练/不算 advantage）：`cot` 模式从单条 4096 采样的 `</think>`/`<action>` token 位置读出任意预算的闭合率；`diag` 模式做真实多轮环境的八个诊断量，评估用上游 `temperature=0.4, do_sample=True`。
- **2a（40 任务，T=1.0）**：`</think>` 闭合率 @512/1024/2048/4096 = 5.0% / 22.5% / 60.0% / 92.5%；出现 `<action>` 比例 = 15% / 40% / 77.5% / 100%。`</think>` token 位置 p25/p50/p75 = 1289 / 1740 / 2573。**⇒ 工作单 §2 的矛盾是"预算确实不够"，不是"那一条 prompt 特别难"。**
- **2b（1×H100）**：vLLM 0.10.2 **1453 tok/s**（86,387 token / 59.5 s），HF generate 约 210 tok/s ⇒ **≈7×**；峰值 66.4 GiB 是 0.85 预留，不是真实需求。
- **2c（4 prompts × G8 = 32 eps，eval 20）**：

| 预算 | parse_fail | env_rejected | hint | 退化组 | R_train | eval_R |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.751 | 0.700 | 0.167 | 0.75 | 0.031 | 0.00 |
| 2048 | 0.389 | 0.353 | 0.210 | 0.75 | 0.188 | 0.00 |
| 4096 | **0.061** | **0.221** | **0.230** | **1.00** | 0.250 | 0.05 |

- **门控**：4096 下 `parse_fail`/`env_rejected`/`hint_turn_frac` 三项通过，`frac_degenerate_groups=1.0` **不通过** ⇒ 判 FAIL，未开 C1-Probe。
- **根因（本轮最重要）**：`R_train=0.25` 但 4 个组全部组内同分 ⇒ **成功集中在"抽到哪个任务"，不是策略随机性**。组内零方差 ⇒ GRPO 优势恒 0，`A_err`/`A_rec` 无从定义。**4 prompts 的规模下问不出"病灶在不在"，测到的是"没有梯度"。** 这与 C1-A 的 `R→0、优势全 0` 是同一现象。
- **解析口径（3 条完整样本证实，是最严重的一处）**：上游 `projection.py:8-20` 取第一个 `<action>…</action>`，我们的 `parse_action` 完全一致；但 `Qwen3-4B-Thinking-2507` **3/3 样本都在 CoT 里引用了 prompt 的 `example: <action>focus on door</action>`**，于是真实动作（如 `go hallway`）被引用顶掉，环境回 `No known action matches` ⇒ 该轮判 err。这解释了 `env_rejected=0.221`、`action_tok` p50(1155) < `think_end_tok` p50(1740)、以及退化组 1.0。候选处置：A 保持上游口径／B 取 `</think>` 后第一个 `<action>`／C 删 prompt 示例行；倾向 B，待外部裁定。
- **KL 已实现**（工作单 §3 选项 a）：k3 `clamp(exp(ref−pol)−d−1,−10,10)` × 0.01，参考策略用 `model.disable_adapter()`，只多一次前向；2 个单测，`tests/` 180 passed / 4 skipped。**尚未在 GPU 上跑过训练步**。
- **成本**：4096 下 32 eps/步 = 604 s；60 步 + 12 次 20 条评估 ≈ 10.5 GPU·h；若对齐 FEEs 的 16 prompts ≈ 48 GPU·h。
- 产物：`runs/hijack_rl/vllm_{cot40,diag_1024,diag_2048,diag_4096,dump3}.json`；日志 `runs/sci_vllm_diag_2122159.*`；回复 `ducc_review/responses/2026-12-29f_step2_response.md`。

---

## E101 C1 Step 3（工作单 2026-12-29h）：KL 冒烟结构性无效（改用直接检查通过）；16 prompts 体检 FAIL，且发现动作语法问题

- **A（KL）**：指定配置在 HF 训练器上要数小时；更关键的是**它在结构上无法验证 KL**——1024 下 `parse_fail` 0.8+ ⇒ 优势全 0 ⇒ `loss=0` ⇒ 梯度 0 ⇒ LoRA 不动 ⇒ policy≡ref ⇒ `kl_loss` 恒 0（两步实测均 0）。改用 `scripts/kl_check.py`：LoRA B=0 时 `kl_loss` 精确为 0；人为扰动后有 3.064，且 `loss` 差 +0.0306 = 0.01×3.064，梯度有限（17.2/99.7）⇒ **接线正确**。
- **B（16 prompts × G8 = 128 eps）**：

| 量 | 4096 | 2048 |
|---|---:|---:|
| `frac_mixed_groups` | **0.1875** | 0.1875 |
| `frac_degenerate_groups` | 0.8125 | 0.8125 |
| `R_train_hint` / `R_train_no_hint` | 0.141 / 0.125 | 0.078 / 0.078 |
| `action_before_think_frac` | **0.668** | 0.311 |
| `reading_differs_rate` | **0.319** | 0.133 |
| `parse_fail` / `env_rejected` | **0.042 / 0.533** | 0.353 / 0.547 |
| `hint_turn_frac` | 0.163 | 0.159 |
| `R_train` / `eval_R` | 0.133 / 0.150 | 0.078 / 0.100 |
| 128 eps 训练 / 20 条评估 | 2036 s / 590 s | 1284 s / 340 s |

- **门控 FAIL**：`mixed=0.1875<0.25` 且 `R_train_hint≈R_train_no_hint`（4096 仅差 1 条 episode）⇒ 主因是"hint 未制造奖励层面异质性"，不只是"没有混合组"。
- **新发现：动作语法**。解析修好后 `parse_fail` 0.389→0.042，但 `env_rejected` 反而 0.221→0.533。模型真实动作如 `go hallway`（合法形式 `go to hallway`）被环境拒绝 ⇒ **一半以上的轮次被判 err，`A_err` 退化为"平均每轮"**。与"引用示例"是两个独立问题。
- **混合组的定量下限**：若组内独立、`p=0.133`，混合组应有 ≈0.68；实测 0.1875（低 3.6 倍）⇒ 组内强相关于任务身份，组均值主要在区分任务难度。16 并行环境只是缓解。
- **成本**：4096 每步 2036 s ⇒ 60 步 + 每 5 步评估 ≈ **37 GPU·h**；2048 ≈ 24 GPU·h（不含训练的第二遍前向与反向，约 +15%）。
- 产物：`runs/hijack_rl/{vllm_diag16_4096,vllm_diag16_2048,kl_check,sci_kl_smoke}.json`；回复 `ducc_review/responses/2026-12-29h_response.md`。

---

## E102 BFCL v4 对齐核查（工作单 2026-12-30 子任务 A）：全部通过；但 **hint 是组级变量，组内异质恒为 0**

- **移植**：新增 `scripts/bfcl_probe.py`（messages 列表提示 + 原始文本动作 + 上游 `clean_model_output`/`default_decode_execute_prompting`）。补依赖：`gym` 用 gymnasium 垫片、`tree_sitter_languages` 垫片、`tenacity` 从基础 conda 复制；BFCL `step` 需全长动作列表；`max_model_len` ≥40960（有一条 32869 token 的 long-context prompt）。
- **A 的 5 项**：① BFCL 无 `<action>` 标签，靠 `clean_model_output` 截断，**天然免疫引用问题**；② `parse_fail`：2048 = 0.147、**4096 = 0.025** ⇒ 用 4096；③ hint 真值已从 env `info` 透传（上游 `bfcl/envs.py:222-227` 加只读字段）；④ `env_rejected` = `"Error:"` 前缀或 JSON `{"error": ...}`，2048 0.113 / 4096 0.100；⑤ 4 条完整轨迹人工检查：无截断、无误解析、报错真实（文件不存在）。
- **决定性发现**：`BFCLMultiProcessEnv.reset` 用 `seeds = np.repeat(base_seeds, group_n)`，同组同 seed ⇒ `rng.random() > 0.5` 的 hint 抽取**组内恒等**。CPU 实测三组 `[F×8|T×8|T×8|T×8]`、`[F×8|T×8|F×8|T×8]`、`[F×8|F×8|F×8|F×8]`；GPU 探针 `hint_uniform_within_group=1.0`。
- **⇒ 后果**：Bi-RGA 的分层收缩基线在 BFCL 上没有对象；`frac_mixed_groups` 只能反映任务难度；`R_train_hint` vs `no_hint` 退化为组间对比。与 SciWorld V8（按 `i%2` 注入、组内天然异质，`hint_turn_frac=0.16`）不同。
- **未跑子任务 B（256 eps）**：其两条门控都度量 hint 造成的组内异质，结构恒为 0；且实测单条 70–75 s，256 条约 5.0–5.3 GPU·h（高于工作单估的 3.8）。已请外部模型裁决（跳过 / 缩小到 64 条 / 或允许改种子 `seed+i` 制造组内异质）。
- 成本 ≈ 0.75 GPU·h（含 4 次移植失败重跑）。产物：`runs/hijack_rl/bfcl_probe_{2048,4096}.json`；回复 `ducc_review/responses/2026-12-30_response.md`。

---

## E103 BFCL balanced 注入（工作单 2026-12-30c）：A′ 四项 CPU 校验全过；B′ 判 BORDERLINE

- **补丁**（`ducc_review/patches/envasscaffold_bfcl_hint.patch`）：`BFCLWorker.reset(force_diverse=None)` 只覆盖 hint 判定，`np.repeat` 不动 ⇒ 同组同题不变；`diverse_mode="balanced"` 时组内按 `j%2` 严格 4/4（与 SciWorld V8 同构），断言 `len(flags)==len(seeds)==num_processes`。
- **A′（CPU，0 GPU）**：同组同题 ✅、`hint_uniform_within_group=0.0` ✅、每组严格 `[4,4,4,4]`、整体 `hint_traj_frac=0.50`，base 类 id 为 `multi_turn_base_{30,51,70}`。
- **实现中踩的两坑**：`build_bfcl_envs` 内部同名局部变量 `categories` 覆盖参数（改名 `category_filter`）；完整性检查须在过滤之前。
- **计时**：base 类 79 s/episode（前测），实际 128 条 36.3 s/episode（多数 episode 提前结束）；long_context 108 s/ep。
- **B′（16 prompts × G8 = 128 eps，base，4096，balanced，1.29 GPU·h）**：`R_train=0.086`（11/128）、`parse_fail=0.094` ✅、`env_rejected=0.113` ✅、`hint_traj_frac=0.50`、`hint_turn_frac=0.50`、`R_train_hint=0.078` vs `no_hint=0.094`（配对差 **−0.016**，−0.45 SE）、`A_hint=−0.016` / `A_no_hint=+0.016`、`A_err=−0.166`、`A_rec=−0.129`、`frac_mixed=0.3125`（5/16，95%CI[0.09,0.54]）、`frac_degenerate=0.6875`、投影触发率 0.25。
- **判定 BORDERLINE**（mixed <0.35 且 hint 差 <0.10 且触发率 <0.30，但 mixed ≥0.25 且触发率 ≥0.10）。
- **关键解读**：BFCL 没有"拦截—重试—救回"，`A_err` 天然为负 ⇒ `p_rescue>p_clean` 前提不存在；group 内相关仍强（iid 应有 0.51 混合组，实测 0.31）。
- **成本**：BFCL 60 步 C1-Probe ≈ **77 GPU·h**（16 prompts）/ 39 GPU·h（8 prompts），远高于 SciWorld 的 37 GPU·h。
- 产物：`runs/hijack_rl/bfcl_diag_base_128.json`、`bfcl_seed_check.json`、`bfcl_timing_base.json`；回复 `ducc_review/responses/2026-12-30c_response.md`。

---

## E104 BFCL 复核（工作单 2026-12-31）：**变体早已对齐**；`A_err|R=1 = +1.49` 但只覆盖 8.5% 的错误轮

- **变体核实**：B′（2130768）与 P1（2132451）的 vLLM 初始化日志都是 `Qwen3-4B-Thinking-2507`；P1 与 B′ 指标**逐位相同**（同模型同 seed）⇒ 工作单 §2.1 的"我们用 Instruct"不成立，P1 属重复实现（1.29 GPU·h），但顺带证明全流程可复现。
- **FEEs 基线误读（工作单 §2.2 成立）**：Table 1 是训练后峰值（L309-310 "peak performance"），23.58%/27.18% 是 SciWorld+BFCL 合并初始平均（L316-318），**没有分 BFCL 子集**。⇒ "BFCL 起跑线 24–35%" 不成立。
- **P0-1 条件均值（128 eps，逐轨迹已落盘）**：

| 量 | 全部 | R=1（11 条） | R=0（117 条） |
|---|---:|---:|---:|
| `A_err` | −0.166 | **+1.486** | −0.550 |
| `A_rec` | −0.129 | **+1.504** | −0.611 |

  - 成功轨迹内 `norm 107 / err 20 / rec 13`；失败轨迹 `norm 1596 / err 216 / rec 132`。
  - **只有 20/236 = 8.5% 的错误轮落在成功轨迹里** ⇒ 边际负值来自失败轨迹（信用正确），而"错误轮继承整条成功轨迹的正优势"这一劫持现象**存在但覆盖面很小**。
  - 投影触发率：边际 0.25，限定成功轨迹 0.3125。
- **门控常量**：`bfcl_probe.GATE` + `compute_gate()`，`hint_turn_frac` 退出判定（BFCL 结构上 ≈0.5），只判 `hint_traj_frac ∈ [0.45,0.55]`。
- **成本**：BFCL 99 条/GPU·h（60 步 16 prompts ≈78 GPU·h/臂）；Plan C1（TACA 数学）估算 240–300 条/GPU·h ⇒ ≈26–32 GPU·h/臂（未实测）。
- 产物：`runs/hijack_rl/bfcl_diag_base_128_thinking.json`（含 `episodes`、`gate`）；回复 `ducc_review/responses/2026-12-31_response.md`。

---

## E105 P0-A（工作单 2026-12-31c Step 1）：组级投影在 err 侧**一次都不触发**；轨迹级会把 20 个"成功轨迹内的错误轮"全部归零

数据：`runs/hijack_rl/bfcl_diag_base_128_thinking.json` 的 128 条 base episodes（16 组）。工具：`scripts/birga_projection_compare.py`（0 GPU）。

| 指标 | 组级（现行 Bi-RGA step 2） | 轨迹级（`err:=min(Ã,0)`, `rec:=max(Ã,0)`） |
|---|---:|---:|
| err 侧触发（组占比） | **0.000（0/16）** | **0.3125（5/16 组；10 条轨迹）** |
| rec 侧触发（组占比） | 0.250（4/16） | 0.3125（5/16 组；24 条轨迹） |
| 投影后 `A_err\|R=1` | **+1.486（未变）** | **0.000** |
| 投影后 `A_rec\|R=0` | −0.157 | 0.000 |
| 移除的梯度质量占比 | **1.36%** | **12.54%** |
| `pathology_prevalence`（§2.4 定义） | 0.3125 | 0.3125 |

- 投影前：`A_err|R=1=+1.486`（20 个错误轮）、`A_rec|R=0=−0.204`（132 个恢复轮）。
- **组级盲区的机制**：一组 8 条里只有 1 条成功时，组内 err 均值为负 ⇒ 投影不触发 ⇒ 该成功轨迹的 20 个错误轮仍拿 +1.49。轨迹级把每个错误轮改为 `min(Ã_i,0)`，把 20 个全部归零。
- **`Scale-Matched` 对照臂**按轨迹级实际移除量应缩放 **×(1−0.1254)=0.875**；组级只需 ×(1−0.0136)=0.986。
- 结论：**轨迹级是方法改进，不是调参**——它不引入超参，闭式，且不改变组内奖励差。
- `kl_coef`：M1 训练器无参考策略、无 KL 项（等价 `kl_coef=0.0`），Plan C1 沿用 0.0 以保持跨环境可比。

---

## E106 Plan C1 冒烟（工作单 2026-12-31c Step 2）：**两道硬门都不过**——4B-Thinking 不遵守标签协议

- **装置**（`scripts/math_probe.py`，复用 TACA 部件）：TACA prompt（`NO_HIS`/`WITH_HIS` + `[Action k, Observation k]` 记忆）、`parse_math_action`、`InformalMathToolGroup.python_code`（subprocess，30 s）、奖励用 TACA 自带规则版 `qwen_math.compute_score`（HF `math_verify` 离线不可得，已记为偏差）。
- **数据**：`dataset/math_lighteval/train.parquet`（镜像 `SevenAIGmbH/MATH-lighteval`，7500 行，Level 3–5 共 5586；答案由 `\boxed{}` 解析）。test 分片两次下载均被镜像截断（无 footer），未使用。
- **结果（4 条 × 2 预算）**：

| 预算 | `tool_call_traj_frac`（≥0.50） | `parse_fail_rate`（<0.05） | 工具调用 | `exec_error_rate` | 平均轮数 | 单条 |
|---|---:|---:|---:|---:|---:|---:|
| 2048 | 0.25 ❌ | 0.833 ❌ | 2 | 0.50 | 1.5 | 6.9 s |
| 4096 | 0.25 ❌ | 0.667 ❌ | 2 | 0.50 | 1.5 | 9.8 s |

- **原始输出（3 条 dump）**：① 10,572 字符、**无任何标签**、think 未闭合；② 12,142 字符、think 闭合但**只有纯 markdown 推导**；③ 2,918 字符、**同一步同时出现 `<python_code>` 与 `<answer>`**（违反"每步恰好一个动作"）。⇒ **不是截断，是协议不遵守**，与 TIR Table 1 的 0.07 次/题一致。
- **换底座**：TACA README 的参考底座是 `Qwen/Qwen2.5-1.5B-Instruct`（非 Math 系列）；该 checkpoint 在 Xet 存储上（`cas-bridge.xethub.hf.co`），集群解析不了，`HF_HUB_DISABLE_XET=1` 也无效。改用共享盘 `/seu_nvme/ogai/models/Qwen2.5-7B-Instruct` 重测（作业 2133779）。
- 结论（待换模型结果确认）：**Plan C1 在 Qwen3-4B-Thinking 上不可用**，按门控不得硬训。

- **换底座复测（Qwen2.5-7B-Instruct，同家族）**：`tool_call_traj_frac=0.0`、`parse_fail=1.0`、`R=0.25`、平均 1 轮、7.7 s/条。原因与 4B 不同：7B 在**一条消息里写完** `<think>`+`<python_code>`+**伪造的 `<tool_response>`**+`<answer>`，违反"单步单动作"；另加了 `strip_pre_think_echo`（丢弃首个 `<think>` 前的指令回声，记录 `echo_stripped_rate`），仍不足以满足 TACA 的"可见文本恰好一个动作开头"。
- **结论**：Qwen3-4B-Thinking 与 Qwen2.5-7B-Instruct 都不满足 TACA 单步协议 ⇒ Plan C1 在现有底座上不可用。

---

## E107 P0-1（工作单 2026-12-31f）：MBPP+ 上"失败轨迹含 rec 轮"= 0/47，组级触发 0/8

- **前提修正**：M1 的 12 个 run 只落盘 `{args, metrics}`，**没有逐轮角色**，无法真正离线统计 ⇒ 用一次 rollout-only 采集重建（`scripts/mbpp_probe.py`，8 prompts × G8 = 64 条，Qwen3-4B-Instruct-2507，与 M1 同 env/同门禁/同角色规则/同重试预算）。
- **结果**：

| 指标 | 值 |
|---|---:|
| 失败轨迹数 | 47 / 64 |
| **失败轨迹中含 rec 轮** | **0（0.0%）** |
| rec 轮 token 质量占全体比例 | **0.0%** |
| err 轮 / rec 轮总数 | 126 / **2** |
| 组级触发（err / rec） | **0/8 / 0/8**，移除质量 **0.0%** |
| 轨迹级触发（err / rec） | 1/8 / 0/8，移除质量 **14.6%** |

- **解读**：MBPP+ 的 `rec` 轮要求"门禁失败后重试且通过"，实际几乎不发生（180 轮里只有 2 轮）；**没有任何失败轨迹含 rec 轮** ⇒ Bi-RGA 的 rec 侧病理在 MBPP+ 上**结构上不存在**。这与 M1 的四臂 null（E95）互为印证：不是方法无效，而是环境不提供该结构。
- **分辨率红线（工作单判据）**：MBPP+ 原留出集 100 题、SE 5.0pp，需 ≥9.8pp 才显著 ⇒ 即便触发率很高也只能作机制佐证；本结果连触发率都不满足，因此**MBPP+ 不宜作为 Bi-RGA 的主环境**。

---

## E108 P1（工作单 2026-12-31f）：stop 序列把工具调用率从 0 拉到 1.0，但 14.8% 的轮次"想完不给动作"

- 配置：Qwen2.5-7B-Instruct，`stop=["</python_code>", "</answer>"]` + `include_stop_str_in_output`，保留 `strip_pre_think_echo`，`max_new=4096`，`max_steps=5`，8 条。
- **首轮**：`tool_call_traj_frac=1.0` ✅、`no_tag_rate=0.038` ✅、`parse_fail=0.154` ❌、`stop_tag_present=0.692` ⇒ vLLM 剥离了 31% 的 stop token。
- **修复**：`repair_stop_tag()` 补回被剥掉的闭合标签（记录 `stop_repaired_rate`）。
- **复测**：`parse_fail=0.148`（4/27 轮）、`stop_tag_present=0.704`、`repaired=0.111`、`tool_call=1.0`、`no_tag=0.0`、`R=0.375`、平均 3.38 轮。
- **定位**：4 条 dump 全部解析成功；`no_tag=0` 说明标签存在于文本，只是不在 `</think>` 之后 ⇒ **失败模式是"想完只写正文、不再给动作"**，属模型协议漏写，非 stop-token 问题。
- 按门控（n=8 等于零失败）**判未通过**；建议在 P2 的 128 episodes 上量化该比例，或采用宽松口径（需明示为装置改动）。

---

## E109 P0-3/P0-4/P1′（工作单 2027-01-01）：泄露天花板测试 **PASS**；err/rec 规则与 MATH-500 就绪

- **D2 方案 A**（`scripts/feedback.py`）：量级触发仍要求 `|k|≥2`，但输出文本**删除 k 与 10^k**，改为"你的答案与参考答案不在同一量级区间，请重新检查单位、系数或数量级"；新增单测断言诊断文本不含 `10^`、`10^{` 或纯数字指数。
- **泄露天花板测试**（`scripts/leak_ceiling.py`，n=60，**沙箱关闭**，长度匹配中性对照）：

| 量 | 值 |
|---|---:|
| 收集到的"首答错误"轨迹 | 60 |
| 对照臂 / 测试臂 | 59 / 59 |
| 对照准确率 | **6.8%** |
| 测试（诊断）准确率 | **0.0%** |
| 差值 | **−6.8pp** |
| 两臂文本长度（均值） | 26.54 / 26.54（完全匹配） |
| `leak_flags` | **0** |

  **判据（修正后）：<5pp 放行** ⇒ 测试臂**没有**因诊断而变好，说明 D2 不携带答案信息 ⇒ **PASS**。
  （负值说明诊断甚至略有干扰，属 n=59 下的噪声，方向上是"无泄露"。）
- **err/rec 规则**（v7.9 意见 1）：新增 `feedback.classify_turn_role`，**纯格式漏写（写了 `\boxed{}` 却无 `<answer>`）记为 `parse_fail`，角色为 `norm`，不参与 err/rec 投影**；单测 `test_protocol_omission_is_not_an_err_turn` 通过（共 9 个 feedback 单测）。
- **`repair_stop_tag` 作用域**已在 docstring 写死：只覆盖"开标签无闭标签"，不覆盖"标签在 `<think>` 内/完全无标签"。
- **P1′**：`HuggingFaceH4/MATH-500` 下载成功，**500 行、500 个唯一题目**（`dataset/math500/test.jsonl`，446 KB）。
- 一次作废重跑：泄漏测试首版因 `d2_answer_form` 返回 `None` 时直接解包而崩溃（白跑 10 分钟），修复后重跑成功。

---

## E110 P2 首轮（工作单 2027-01-01）：**weak 臂几乎全过门控**；strong 臂因 `make_diagnostic` 的 `None` 解包崩溃（已修，重跑中）

- 配置：Qwen2.5-7B-Instruct，stop 序列，Level 3–5，16 prompts × G8 = **128 episodes**，`max_steps=5`，`max_new=4096`。
- **weak 臂结果**（`runs/hijack_rl/p2_weak.json`）：

| 门控项 | 值 | 判据 | 结果 |
|---|---:|---|---|
| `tool_call_traj_frac` | **0.953** | ≥0.50 | ✅ |
| `parse_fail_rate`（strict） | **0.2045** | <0.20 | ⚠️ **略超**（差 0.0045） |
| `no_tag_rate` | 0.0756 | <0.10 | ✅ |
| `exec_error_rate` | 0.306 | ∈[0.10,0.60] | ✅ |
| `frac_mixed_groups` | **0.8125** | ≥0.40 | ✅ |
| `pathology_prevalence` | **0.5625** | ≥0.25 | ✅ |
| 成本折算（128 eps = 379 s ⇒ 60 步） | **≈6.3 GPU·h** | ≤35 | ✅ |
| `R` / 平均轮数 / 单条 | 0.391 / 3.2 / 2.96 s | — | — |

- **⇒ 这是迄今第一个在"混合组比例"和"病理流行度"上双双远超阈值的环境**：mixed 0.81（BFCL base 是 0.31，SciWorld 是 0.19），pathology 0.56（门槛 0.25）。
- **strong 臂崩溃**：`make_diagnostic` 直接解包了 `d1_exec_failure`/`d2_answer_form` 的返回值，而两者都可能返回 `None`（与泄漏测试同一个 bug 家族）。已修并加单测（现 10 个 feedback 单测全过）。
- **新增双口径**：`parse_fail_strict`（只认动作标签）/ `parse_fail_loose`（也接受裸 `\boxed{}`）/ `protocol_omission_rate`，两臂重跑一并产出。

- **P2 两臂结果（重跑，含双口径）**：

| 量 | weak | strong | 判据 |
|---|---:|---:|---|
| `R` | 0.406 | **0.406** | — |
| `tool_call_traj_frac` | 0.953 | 0.977 | ≥0.50 ✅ |
| `parse_fail_strict` | 0.206 | 0.232 | <0.20 ⚠️ 略超 |
| `parse_fail_loose` | **0.008** | **0.005** | <0.05 ✅ |
| `protocol_omission_rate` | 0.133 | 0.142 | — |
| `frac_mixed_groups` | **0.813** | **0.750** | ≥0.40 ✅ |
| `pathology_prevalence` | **0.625** | **0.750** | ≥0.25 ✅ |
| `recovery_rate` | 0.268 | 0.227 | — |
| `feedback_leak_rate` | 0 | 0 | 必须 0 ✅ |
| `feedback_tokens_per_ep` | 0 | 3.1 | — |
| 成本（128 eps） | 389 s | 372 s | 60 步 ≈ 6.3 GPU·h ✅ |

- **关键读数**：① **强反馈档没有带来任何恢复增益**（`ΔR = 0.000`，`recovery_rate` 反而略降）——诊断以 `D2_wrong`（"答案不正确"，31 次）为主，模型本来就知道自己错了，信息量不足；`D3_no_verify` 12 次、`D2_type` 10 次、`D1_timeout` 5 次、`D2_unparsable` 1 次。② 双口径差距巨大：strict 0.21–0.23 vs loose 0.005 ⇒ **13–14% 的轮次是"写了 `\boxed{}` 却漏 `<answer>`"的格式漏写**，正是 v7.9 意见 1 要排除的那批。③ **机制结构首次双双过线**：mixed 0.75–0.81、pathology 0.63–0.75（此前 BFCL base 0.31、SciWorld V8 0.19）。
- **门控裁定**：`tool_call`、`mixed`、`pathology`、成本、`leak_rate` 全部通过；**仅 `parse_fail_strict` 以 0.006–0.032 之差略超 0.20**；`R_strong−R_weak` 无差异（在 n=128 的噪声内）。

---

## E111 工作单 2027-01-02：轨迹级触发率 **8.6%/11.7%**（非"极其充沛"）；组级盲区在此环境同样成立；五臂模块就绪

- **补算（0 GPU，从 `p2_{weak,strong}.json` 的 `episodes`）**：

| 量 | weak | strong | 门控 |
|---|---:|---:|---|
| 轨迹级 err 触发（`A_err>0`） | **8.6%（11/128）** | **11.7%（15/128）** | <5% 停 / ≥10% 放行 |
| 轨迹级 rec 触发（`A_rec<0`） | **7.8%（10/128）** | **10.2%（13/128）** | 同上 |
| 违规幅度 `A_err`（超出 0 的均值） | 0.775 | 0.886 | ≥0.2 ✅ |
| 违规幅度 `|A_rec|`（低于 0 的均值） | 1.115 | 0.914 | ≥0.2 ✅ |
| `A_err` 成功/失败轨迹 | +0.733 / −0.690 | +0.922 / −0.592 | — |
| `A_rec` 成功/失败轨迹 | +1.040 / −0.858 | +0.918 / −0.495 | — |
| 组级 `A_err` 均值 | **−0.324（仅 2/13 组 ≥0）** | −0.323（3/16） | 组级盲区 |
| 组级 `A_rec` 均值 | −0.443（5/11 组 <0） | −0.142（6/13） | 同上 |
| `removed_grad_mass`（traj 规则） | **8.6% → γ=0.914** | 11.2% → γ=0.888 | Scale-Matched 校准 |

- **判定**：weak 处于 5–10% 的灰区（不停、也不满足"放行"的 ≥10%）；**strong 的 err 11.7%、rec 10.2% 过 10% 线，幅度 0.89/0.91 远超 0.2**。
- **组级盲区再次成立**：组级均值为负、几乎不触发，但两臂各有 11/15 条轨迹 `A_err>0`。
- **Q1/Q2 核查**：两臂任务序列逐条相同（同 seed 同采样）；128 条中 98 条 `R` 相同、38 条轮数相同（诊断改变后续轮次）；`feedback_tokens_per_ep` 口径为"仅诊断文本 chars//4"（59 次诊断 → 3.08/条），不含观测正文。
- **五臂封装**：`scripts/birga_advantage.py`（vanilla / tacaAP / biGroup / biTraj / scaleMatched），`scaleMatched` 的 γ **由本臂 batch 自算**、每步落盘；9 个单测（与 feedback 合计 19 个）全过。

---

## E112 工作单 2027-01-03：`tacaAP` 范围修正为**全部工具调用 token**（span 级）；per-turn 记录补齐

- **`tacaAP` 双修**（`scripts/birga_advantage.py`）：
  - **范围**：`Z` = 组内**所有**含工具调用的轮次（成功轮 / err 轮 / rec 轮），不再只限 err；
  - **符号**：`b = max(−mean(Z), 0)`，仅在 `Z` 的位置上平移（TACA Eq.(6) 原意：均值为负时上移，保留正信用）。
  - **粒度选择 A（span 级）**：优先用 `ntok_tool`（`<python_code>…</python_code>` 的 token 数），缺失时回落到整轮 `ntok`（即 B 方案）——**回落到 B 会在结果里体现为 `ntok_tool` 缺失，需在论文注明**。
- **per-turn 记录**（`math_probe.py`）：新增 `turns_detail`，每轮 `{role, ntok, has_tool_call, ntok_tool}`，并进入 `episodes` 落盘；`ntok` 只计 completion，与 loss 口径一致。
- **`feedback_tokens_per_ep` 改为真实 tokenizer 计数**（此前是 `chars//4`）。
- **单测**：新增 4 个 tacaAP 测试（工具 token 均值精确归零、非工具轮不被平移、均值非负时 `b=0`、工具 token 上的轨迹间优势差不变）；`birga_advantage` 13 + `feedback` 10 = **23 passed**。
- 说明：`apply_arm` 现在可以直接吃 `turns_detail`；训练器只需把每轮的 `prompt/completion` 一并传给 loss。

---

## E113 训练器 smoke 通过；五臂 + 强档两臂并行开跑

- **smoke（vanilla，4 prompts × G8，1 步）**：`loss=-0.03236`、`grad_norm=0.0830`、`R=0.25`、`n_turns=100`（err 20 / rec 1）、`frac_degenerate_groups=0.25`、`s_per_step=119.0`、`adapter_id=1` ⇒ **loss/grad 有限、γ 与移除质量落盘、适配器每步刷新并成功重载**。
- **smoke 期间修复的四个实现问题**（均属训练器，不涉及方法）：prompt 未按 G8 展开 ⇒ ZeroDivision；全词表 softmax OOM ⇒ 分块 logsumexp；整条轨迹一次前向 OOM ⇒ 逐轮 micro-batch；多轮图累积 OOM ⇒ 每轮 backward 累加。另把 vLLM 预留降到 0.35、并发上限 64。
- **成本**：4 prompts 119 s/步 ⇒ 16 prompts ≈8 min/步 ⇒ 60 步 ≈8 GPU·h/臂。
- **按用户指示改为多卡并行**：`2137507`（五臂数组，弱档）+ `2137508`（vanilla/biTraj，强档数组）同时提交，七个作业并行，总 GPU·h 不变。

---

## E114 五臂 60 步 + MATH-500：**`biTraj` 0.400 vs `scaleMatched` 0.354** —— 增益来自角色定向，不是降学习率

- 训练：五臂弱档 seed=0，各 60 步（270 s/步），训练集 `R` 全程均为 0.250（无语义差异，符合"60 步属早期"）。
- **MATH-500（n=500，SE=2.14pp，温度 0.4）**：

| 臂 | MATH-500 | vs vanilla | z（差值/SE_diff） |
|---|---:|---:|---:|
| vanilla | 0.356 | — | — |
| tacaAP | 0.364 | +0.8pp | +0.26 |
| biGroup | 0.368 | +1.2pp | +0.40 |
| **biTraj** | **0.400** | **+4.4pp** | **+1.45** |
| **scaleMatched** | **0.354** | −0.2pp | −0.07 |

- **关键对照成立**：`scaleMatched` 移除了同样量级的梯度质量（γ=0.939、移除 6.1%，与 biTraj 的 4.9% 匹配），**却没有任何提升**。⇒ "+4.4pp 不是降有效学习率造成的"，这是本轮唯一的机制证据。
- **统计口径**：`biTraj − scaleMatched = 4.6pp`，差值 SE≈3.0pp，z≈1.5 ⇒ **单 seed 不显著**。按工作单 §5，+2.0pp 是**算力分配门**（已过），非显著性检验；已提交 seed=1,2（vanilla/biTraj/scaleMatched 三臂 × 2 seed = 6 作业，作业 2139266）。
- **必须声明的偏差**：`scaleMatched` 的评测抓的是它训练到 ~50/60 步时的 checkpoint（评测先跑），跑满 60 步后需重评一次。
- 按难度分层（vanilla）：L1 0.535 / L2 0.478 / L3 0.362 / L4 0.336 / L5 0.231；工具调用率 0.984。

### E114 更正（同日 13:40）：`scaleMatched` 终态评测为 **0.382**，与 `biTraj` 仅差 1.8pp

- 上一版把 `scaleMatched` 的 0.354 当作终态，**那其实是它 ~50/60 步的中间 checkpoint**。它跑满 60 步后重评为 **0.382**。
- 更新后的对照：

| 臂 | MATH-500 | vs vanilla | z |
|---|---:|---:|---:|
| vanilla | 0.356 | — | — |
| tacaAP | 0.364 | +0.8pp | +0.26 |
| biGroup | 0.368 | +1.2pp | +0.40 |
| **biTraj** | **0.400** | +4.4pp | +1.45 |
| **scaleMatched（终态）** | **0.382** | +2.6pp | +0.86 |
| ~~scaleMatched（50 步，作废）~~ | ~~0.354~~ | — | — |

- **⇒ "增益来自角色定向而不是降学习率"这一判断现在不成立**：等训练长度下 `biTraj − scaleMatched = 1.8pp`，差值 SE≈3.0pp，**z≈0.6，不可区分**。正确的表述是：**`biTraj` 相对 vanilla 有 +4.4pp 的点估计（z≈1.45，单 seed 不显著），但相对等量降梯度的对照仅 +1.8pp（z≈0.6），当前证据不足以把增益归因于角色定向。**
- 教训：**评测必须与训练同一条 checkpoint 时点**，否则对照会被欠训练低估。这条已写入偏差清单。

---

## E115 五臂三 seed 终局（MATH-500，seed 0/1/2 × 60 步）：**biTraj 点估计最高但不显著**

| 臂 | seed 0 | seed 1 | seed 2 | 均值 | sd |
|---|---:|---:|---:|---:|---:|
| vanilla | 0.356 | 0.370 | 0.346 | **0.3573** | 0.0121 |
| **biTraj** | 0.400 | 0.356 | 0.366 | **0.3740** | 0.0231 |
| scaleMatched | 0.382 | 0.334 | 0.358 | **0.3580** | 0.0240 |

差值（df=4）：

| 对比 | 差 | SE | t |
|---|---:|---:|---:|
| biTraj − vanilla | **+1.67pp** | 1.50pp | **+1.11** |
| biTraj − scaleMatched | +1.60pp | 1.92pp | +0.83 |
| scaleMatched − vanilla | +0.07pp | 1.55pp | +0.04 |

- **判定：null（不显著）**。`biTraj` 的点估计比两臂都高约 1.6pp，但 t≈1，三 seed 下无法与噪声区分。
- **seed 0 的 +4.4pp 没有复现**（seed 1 反转为 −1.4pp）⇒ 单 seed 的那条"机制证据"是噪声，已在 E114 撤回。
- **`scaleMatched` 与 vanilla 几乎相同（+0.07pp）**：等量降梯度本身不带来提升；`biTraj` 那 1.6pp 既不能归因于"降学习率"，也尚未能归因于"角色定向"——需要更多 seed 或更长训练。
- **两个 checkpoint 时点事故**（`scaleMatched` 50 步、`s2` 两臂 44 步被提前评测）均已重评，表中数字全部来自 60 步终态。
- 成本：训练 8 组 × 60 步（弱档五臂 + 强档两臂 + seed1/2 六臂）≈ 60 GPU·h；评测 12 次 × 500 题 ≈ 3 GPU·h。

**结论与工作单 §4 的预注册一致**：60 步内无差异**不构成**"Bi-RGA 无效"的证据；但**三 seed 均值为 +1.67pp、t=1.11**，若要在论文里主张有效，需要更长训练（FEEs 用 200 步）或更多 seed。

---

## E116 P1（工作单 2027-01-05）：OlympiadBench 上 **biTraj 反而略低**（三 seed 方向一致）

- 数据：`OE_TO_maths_en_COMP`（**674 题，全部有 final_answer**；注意 `TP_TO_maths_*` 那支是 503 道定理证明、无答案，不能用）。
- 修复的两个坑：① pandas 的 `final_answer` 是 numpy 数组，只判 `list/tuple` 会让 gold 变成 `"['2']"` ⇒ 首轮 500 题全判 0；② 有题目的 prompt 超过 16k token（最长 16,440）⇒ 评测上下文提到 24k。
- 结果（step-60 checkpoint，T=0.4，avg@1）：

| 臂 | seed 0 | seed 1 | seed 2 | 均值 | sd |
|---|---:|---:|---:|---:|---:|
| vanilla | 0.2107 | 0.2166 | 0.2270 | **0.2181** | 0.0083 |
| **biTraj** | 0.2018 | 0.2151 | 0.2181 | **0.2117** | 0.0087 |
| scaleMatched | 0.2136 | 0.2092 | 0.2255 | **0.2161** | 0.0084 |

- **配对差**：−0.89 / −0.15 / −0.89pp，**均值 −0.64pp（se 0.25pp，t≈−2.6，df=2）**；三 seed **方向全为负**。
- **⇒ 与"MATH-500 是 TACA 最弱战场、换到 OlympiadBench 应放大效应"的预期相反**：OlympiadBench 上 `biTraj` 不但没有增益，还略低于 vanilla；`scaleMatched` 与 `biTraj` 几乎相同（0.2114 vs 0.2117），说明二者在更难基准上都无法与 vanilla 拉开差距。
- 口径声明：**avg@1**（评测是 T=0.4 采样，单样本）；674 题/臂、每臂 SE≈1.59pp，配对设计把 SE 压到 0.25pp。

---

## E117 P3（工作单 2027-01-05）：E1-lite 收紧后泄露**未降反升**；E1 诊断 R +7.1pp 但不显著

- **E1（含两个原理名）泄露天花板**（n=60，关沙箱，长度匹配对照）：对照 3.3% vs 测试 8.3% ⇒ **+5.0pp**（边界）。
- **E1-lite（只给领域、不给原理名）**：对照 1.7% vs 测试 8.3% ⇒ **+6.7pp，判 LEAK(5–20pp)**。
  **⇒ 收紧信息量没有降低"沙箱关闭时的正确率提升"**；两版在 n=60、SE≈4pp 下不可区分（2/60 vs 5/60）。
  **⇒ 方法学问题**：该测试把"有信息量的提示"与"泄露答案"混在一起——沙箱关了，模型仍能推理，任何领域提示都会帮它重新想起解法。**这是测试设计的问题，不是 E1 实现了泄露**（E1 文本里没有数值、没有步骤，`leak_flags=0`）。
- **E1 128-ep 诊断**（`runs/hijack_rl/p2_e1.json`）：

| 量 | weak | strong(D2) | **E1** |
|---|---:|---:|---:|
| `R` | 0.406 | 0.406 | **0.477** |
| `recovery_rate` | 0.268 | 0.227 | 0.238 |
| `pathology_prevalence` | 0.625 | 0.750 | 0.750 |
| `frac_mixed_groups` | 0.813 | 0.750 | 0.750 |
| `tool_call_traj_frac` | 0.953 | 0.977 | 0.992 |
| `parse_fail`（strict） | 0.206 | 0.232 | 0.245 |
| 反馈 token/条 | 0 | 3.1 | **38.5** |
| `feedback_leak_rate` | 0 | 0 | **0** |

  **+7.1pp 的 R 提升**（0.406→0.477）在 n=128 下 SE≈6.2pp（z≈1.15）**不显著**；`recovery_rate` 反而略低于 weak。
- 结论：**E1 这个"定理/原理名注入"版本既没通过泄露门控（按预注册阈值），也没能显著提升恢复率**；要让它成立，需要更强但仍不泄露的定位信息（这是 P3 设计层面的问题），或把泄露测试改成"只允许一步、禁止任何后续推理"的更严设置。

---

## E118 P4-a / P4-d（工作单 2027-01-07）：**Gemini 的 4.86% 有出处**（= biTraj 的 removed_grad_mass）

- **P4-a（0 GPU，五臂弱档 60 步，`p2_train_*.json`）**：

| 臂 | **MGM**（removed grad mass） | R 均值 | R@1 → R@60 | err 轮% | rec 轮% | 有效混合组 | γ |
|---|---:|---:|---|---:|---:|---:|---:|
| vanilla | 0.0000 | 0.2501 | 0.250 → 0.266 | 23.9 | 5.2 | 0.742 | — |
| tacaAP | 0.0351 | 0.2504 | 0.266 → 0.312 | 23.7 | 5.0 | 0.718 | — |
| biGroup | 0.0140 | 0.2503 | 0.289 → 0.195 | 23.1 | 5.0 | 0.736 | — |
| **biTraj** | **0.0486** | 0.2457 | 0.227 → 0.273 | 23.4 | 4.9 | 0.726 | — |
| scaleMatched | 0.0515 | 0.2488 | 0.297 → 0.195 | 23.2 | 5.1 | 0.730 | 0.949 |

- **`R_train` 逐 5 步**（vanilla）：`0.250, 0.242, 0.250, 0.297, 0.188, 0.242, 0.195, 0.211, 0.219, 0.281, 0.219, 0.242` ⇒ **在 0.19–0.30 抖动、无爬升趋势**。
- **⇒ 两个承重数字的结论**：**MGM = 4.86% 有出处**（就是 biTraj 的 0.0486，弱档数学 run）；**"R_train 停在 0.250"也成立**（均值 0.2457–0.2504，无趋势）。Gemini 的诊断前提**站得住**。
- **P4-d（0 GPU，三 seed）**：`exec_error_rate` = 22.8–23.9%，**同 seed 内三臂完全相同** ⇒ 工具健康度没有先于准确率分叉。**`ERR` 训练器未落盘**（仅记录 `R` 与 err/rec 轮数），需补日志才能报。

---

## E119 P4-b / R-2（工作单 2027-01-07）：**step-0 基线 0.410，60 步训练使所有臂低于基座**

- **P4-b（基座模型，无 adapter，T=0.4 avg@1）**：

| 模型 | MATH-500 | OlympiadBench |
|---|---:|---:|
| **基座（step 0）** | **0.410** | *待* |
| vanilla @60 | 0.356 | 0.2181 |
| biTraj @60 | 0.400 | 0.2117 |
| scaleMatched @60 | 0.358 | 0.2161 |

**⇒ 60 步 GRPO 使 MATH-500 从 0.410 掉到 0.356–0.400（−1.0 到 −5.4pp）。** 这重新解释了三 seed 的"biTraj +1.67pp"：那是**两个都低于基座的臂之间**的差，不能读作"方法有效"；也说明 60 步训练的净效应是**负的**（与 Gemini 的"欠更新"判断相反：不是更新不够，是**更新有害**）。
- **R-2 盲提取健全性检查**：只给 R-Prefix（27% 前缀）、不给原题、禁推理、限 12 token ⇒ **hit_rate = 0.0**（60/60 未答出）⇒ 前缀不携带最终答案。按工作单 §1，此项**不是门控**，仅记录。

### E119 续：R-3（R-Prefix 128-ep 诊断）——**两项门控同时不满足**

| 量 | 值 | 门控 |
|---|---:|---|
| `R_hint`（64 条，组内偶数位注入） | **0.375** | — |
| `R_no_hint`（64 条） | **0.391** | — |
| **`R_hint − R_no_hint`** | **−1.6pp** | 需 ≥ +15pp ❌ |
| **MGM（removed_grad_mass, biTraj 规则）** | **8.6%** | 需 ≥ 15% ❌ |
| 有效混合组 / `pathology_prevalence` | 0.688 / 0.438 | — |
| `tool_call_traj_frac` / `parse_fail` | 0.906 / 0.224 | — |

- **⇒ 27% 的参考解前缀既没提升成功率（−1.6pp），也没把 MGM 拉过 15%**：R-Prefix 在当前规格下**没有造出右区**。
- 与 E119 的基座 0.410 合看：**连"干净"的 0.391（no-hint）也低于基座**，说明 60 步量级的 GRPO 在 MATH 上普遍有害，脚手架无法把损失补回来。
- 建议（待外部裁定）：提高前缀长度/改为"每步注入下一步"、或把脚手架从"解法开头"换成"逐步验证反馈"；否则右区路线不成立。

### E119 续 2：OlympiadBench 基座与曲线首点

- **OlympiadBench 基座（step 0）= 0.21068**，与 vanilla@60（0.21068）**逐位相同** ⇒ **60 步训练在难基准上零影响**；而 biTraj@60 是 0.2018。
- **MATH-500**：基座 0.410 → vanilla@step80 **0.370**（仍低于基座）。
- **⇒ 两个基准对训练的反应不同**：MATH-500 上训练有害（−1 到 −5pp），OlympiadBench 上无影响。这与"训练任务来自 math_lighteval L3–5、与 MATH-500 同分布、与 OlympiadBench 不同分布"一致——**训练把模型拉向训练分布，代价是 MATH-500 上的退化**。

---

## E120 P2 分叉探路（seed 0，60→200 步，Bare MATH-500）：**没有分叉**

| step | vanilla | biTraj | 差 |
|---:|---:|---:|---:|
| 80 | 0.370 | 0.388 | +1.8pp |
| 100 | 0.352 | 0.366 | +1.4pp |
| 120 | 0.348 | 0.400 | +5.2pp |
| 140 | 0.352 | 0.362 | +1.0pp |
| 160 | **0.394** | 0.374 | **−2.0pp** |
| 180 | 0.380 | 0.396 | +1.6pp |

- 基座 0.410；**两臂全程都在基座以下抖动**（0.348–0.400）。
- `≥120` 区间：均值 **+1.45pp**，范围 −2.0 到 +5.2pp，**每个点都 ≥+3.5pp 的判据不成立** ⇒ **seed 0 无分叉**。
- 与 E119 的 MGM 4.86%、R_train 无趋势一致：**干预量太小，且训练本身在 MATH-500 上是有害的**，分叉没有出现的物质基础。
- 待补：seed 1 的同一曲线（续训进行中，98/140）。

---

## E121 R-2（工作单 2027-01-09）：**prompt 注入 +10.9pp，观测注入无效**——与工作单 §3 的预期相反

- 50% 蓝图、128 ep、组内奇偶注入（无条件）：

| 注入位置 | `R_hint` | `R_no_hint` | **ΔR** | MGM | 病理流行度 | parse_fail |
|---|---:|---:|---:|---:|---:|---:|
| **prompt（初始提示）** | 0.4375 | 0.3281 | **+10.9pp** | 6.5% | 0.375 | 0.199 |
| **first_tool（首条观测）** | 0.375 | 0.391 | −1.6pp | 7.3% | 0.500 | 0.200 |

- **⇒ 数据不支持"注入观测更好"的假设**：蓝图放在**初始提示里**才起作用（+10.9pp），放进首条 tool_response 完全无效（−1.6pp）。
- ⇒ 与 27% 前缀（E119，−1.6pp）相比，**50% 蓝图把 ΔR 从 −1.6 拉到 +10.9pp**：长度是主因，位置是次因（且方向与预期相反）。
- **门控**：ΔR 需 ≥+15pp（**10.9pp，未达**）、MGM 需 ≥15%（**6.5%，未达**）。
- **GRPO 语义的代价（证实工作单 §3）**：prompt 注入使组内 8 条的 prompt 不同（4 带蓝图 4 不带）。**这是有效性与语义的权衡**：有效的那版恰好是偏离 GRPO 共享 prompt 假设的那版。若采用它，必须在论文里明写"组内 prompt 在注入臂上不再完全相同"。

### E121 续：R-2 完整网格（四格）与 P0-1 实现核查

| 位置 / 比例 | `R_hint` | `R_no_hint` | **ΔR** | MGM | 病理 | rec |
|---|---:|---:|---:|---:|---:|---:|
| prompt 30% | 0.391 | 0.375 | +1.6pp | 6.2% | 0.62 | 27% |
| **prompt 50%** | **0.438** | **0.328** | **+10.9pp** | 6.5% | 0.38 | 36% |
| prompt 70% | 0.484 | 0.547 | **−6.2pp** | 8.6% | 0.56 | 36% |
| tool 50% | 0.375 | 0.391 | −1.6pp | 7.3% | 0.50 | 21% |

- **非单调**：30% 太弱、**50% 最佳**、70% 反噬；观测注入在所有比例都无效。
- **门控**：ΔR 上限 10.9pp（需 ≥15）、MGM 上限 8.6%（需 ≥15）⇒ **强异质前提未达成，模块 1 仍不应启用**。
- **P0-1 实现核查（dump 8 条）**：注入轨迹的 prompt 里确实含蓝图标记与真实解法文本（1075 vs 504 字符），组内 4/8 严格奇偶 ⇒ **注入实现正确，不是格式 bug**；R-3（27%）的失效属"文本太弱"，E119 结论维持有效。

---

## E122 双轴度量接线 + R-2 精确复算（工作单 2027-01-11 · Step 1，0 GPU）

### E122.1 代码（Step 1 ①–⑤）

| 项 | 落点 |
|---|---|
| `vanilla_adv` 与 `base_adv` 并列保存 | `birga_advantage.apply_arm` 内 `_set_vanilla_reference` |
| `MGM_sign` / `MGM_mag` / `TIM` / `dA_clean_assist` | `birga_advantage.dual_axis`，trainer 每步落盘 |
| R-Prefix（prompt 位）注入进 trainer | `--rprefix-frac`，**组内奇偶**（展开 G 之后再注入，避免 hint 变成组常量） |
| `scaleMatched` 预注册固定系数 | `--scale-gamma`；**未给则直接报错退出**，禁止回落到"实时 γ" |
| 离线复核脚本 | `scripts/dual_axis_metrics.py`（独立实现，与库逐位对照） |

单元测试 `tests/test_birga_advantage.py` 20 passed（新增 4 条：vanilla_adv 记录、TIM=0/正、固定 γ、批次 γ 标记）。

### E122.2 精确 TIM：**33.4%，不是 13.8%**

hint 标记按"组内偶数位"从索引重建，并逐位对齐存档 `R_hint`（四格全部相等），故离线复算是精确的。

| 格 | 臂 | `TIM` | `MGM_sign`（token 权） | `MGM_mag` | `dA_clean_assist` | `dA_clean_final` |
|---|---|---:|---:|---:|---:|---:|
| prompt 30% | biStrat | 29.2% | 13.9% | 0.200 | −0.143 | −0.143 |
| | biTraj | 5.2% | 5.2% | 0.036 | 0.000 | −0.039 |
| | **biFull** | **33.0%** | **18.1%** | 0.226 | −0.143 | −0.173 |
| prompt 50% | biStrat | 29.6% | 14.3% | 0.172 | +0.025 | +0.025 |
| | biTraj | 5.0% | 5.0% | 0.029 | 0.000 | −0.075 |
| | **biFull** | **33.4%** | **18.6%** | 0.194 | +0.025 | −0.053 |
| prompt 70% | biStrat | 34.9% | 16.9% | 0.274 | −0.196 | −0.196 |
| | biTraj | 5.4% | 5.4% | 0.042 | 0.000 | −0.012 |
| | **biFull** | **38.8%** | **21.2%** | 0.305 | −0.196 | −0.214 |
| tool 50% | biStrat | 11.0% | 3.9% | 0.058 | −0.052 | −0.052 |
| | biTraj | 5.2% | 5.2% | 0.028 | 0.000 | −0.077 |
| | **biFull** | **15.8%** | **8.9%** | 0.083 | −0.052 | −0.126 |

**三条硬结论**：

1. **TIM(prompt 50%, biFull) = 33.4%**，是解析估算 13.8% 的 **2.4 倍** ⇒ 13.8% 的估算严重低估，`TIM > 10%` 的门控**轻松通过**（不用等冒烟就有把握）。
2. **干预几乎全来自模块 1**：biStrat 29.6% vs biTraj 5.0%。**历史 MGM（biTraj 口径，回合加权）只有 6.5%** ⇒ 只数符号错配会漏掉 80% 以上的干预量，**双轴框架的必要性由数据坐实**。
3. **`dA_clean_assist` 两个口径分叉**：模块 1 口径 +0.025（prompt 50% 是四格中唯一为正的），但叠加模块 2 后 `dA_clean_final = −0.053`——因为模块 2 会把**成功轨迹里早期 err 轮的正优势清零**（如 `neen` 型轨迹 prompt 1.46 → 0.85）。⇒ 工作单 Step 2 的门控须写明用**模块 1 口径**，否则 `biFull` 会因模块 2 的副作用被误判成"机制没生效"。

### E122.3 R-2 四格补报（Step 1 ⑤）

| 格 | R | `R_hint` | `R_no_hint` | ΔR | `mean_turns` | `parse_fail` strict / loose | `protocol_omission` | `no_tag` | `frac_mixed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prompt 30% | 0.383 | 0.391 | 0.375 | +1.6pp | 2.67 | 0.2135 / 0.0205 | 0.1345 | 0.1023 | 0.813 |
| **prompt 50%** | 0.383 | 0.438 | 0.328 | **+10.9pp** | 2.90 | 0.1995 / 0.0081 | 0.1294 | 0.0889 | 0.750 |
| prompt 70% | 0.516 | 0.484 | 0.547 | −6.2pp | 2.59 | 0.2078 / 0.0030 | 0.1717 | 0.1145 | 0.875 |
| tool 50% | 0.383 | 0.375 | 0.391 | −1.6pp | 2.85 | 0.2000 / 0.0137 | 0.1260 | 0.0795 | 0.688 |

- **strict 与 loose 差 ~19pp ⇒ 协议漏写率 ~13–17% 是真实存在的**（写了 `\boxed{}` 却没写 `<answer>`），与工作单里"格式漏写不算 err"的口径一致；`no_tag_rate` 8–11% 是更宽的同一现象。
- 70% 的 `protocol_omission` 最高（17.2%），与该格 `R_no_hint > R_hint` 同向：**长蓝图更容易诱发"只写 boxed 不写 answer"**，这一格的成功率对格式口径敏感。

### E122.4 70% 异常：分组配对检验 ⇒ **网格整体无可靠排序**

用 16 个组各自的 ΔRᵍ 做单样本 t（同格内 4 带/4 不带，配对）：

| 格 | ΔR | 组间 SE | t | 正号组 |
|---|---:|---:|---:|---:|
| prompt 30% | +1.6pp | 9.3pp | +0.17 | 6/16 |
| prompt 50% | +10.9pp | 8.2pp | **+1.33** | 6/16 |
| prompt 70% | −6.2pp | 12.2pp | −0.51 | 8/16 |
| tool 50% | −1.6pp | 4.8pp | −0.32 | 3/16 |

- **"70% 反噬"是 −0.51 SE 的噪声；"50% 最佳"也只有 +1.33 SE（6/16 组为正）**。格间同任务配对差：50−70 为 +17.2pp（t=+1.15）、50−tool50 为 +12.5pp（t=+1.52）。
- ⇒ **R-2 网格只能支持"prompt 位有效、tool 位无效"的定性判断，不能支持"50% 是甜点"的定量结论**。50% 作为默认值保留，但论文里不能写成"扫描出的最优比例"。

### E122.5 待办

- Step 2 冒烟（job 2144516）已提交：`biFull` × prompt 50% × 5 步，产出 `TIM` / `dA_clean_assist` / `grad_norm` / **实测单步成本** / `γ_ref = 1 − TIM_ref`。
- Step 3 六臂表待 Step 2 测速后定预算；seed-1 续训（118/140、111/140）仍在跑。

### E122.6 口径勘误：历史 eval 是 500×1，不是 avg@4

- `scripts/math_eval.py` 一题一行、每题一次采样（T=0.4），**没有四次重采样**；E113–E121 全部这个口径。
- 每臂 SE ≈ 2.17pp、差值 SE ≈ 3.07pp（工作单按 avg@4 估的是 1.10 / 1.55pp）。
- ⇒ **`≥+3.0pp` 门控实际只有 1.0 SE**。已把三种选项（保持 500×1 / 全改 avg@4 / 只终态 avg@4）交外部模型裁决，集群侧不自行改口径。

---

## E123 Step 2 冒烟（job 2144516）：TIM 27.2% 过门，但 **`dA_clean_assist` 五步全负、hint 增益归零**

`biFull` × prompt 50% × 5 步 × lr 1e-6 × seed 0 × feedback weak，共 640 条轨迹。

| step | R | `R_hint` | `R_no_hint` | TIM | `MGM_sign` | `MGM_mag` | `dA_clean_assist` | n_clean | grad_norm | s/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.211 | 0.219 | 0.203 | 27.6% | 5.2% | 0.139 | −0.116 | 13 | 0.035 | 361 |
| 2 | 0.242 | 0.234 | 0.250 | 25.2% | 14.0% | 0.143 | −0.060 | 16 | 0.038 | 259 |
| 3 | 0.289 | 0.266 | 0.313 | 26.4% | 18.7% | 0.151 | −0.173 | 20 | 0.038 | 308 |
| 4 | 0.211 | 0.219 | 0.203 | 25.6% | 13.9% | 0.146 | −0.053 | 13 | 0.037 | 372 |
| 5 | 0.195 | 0.203 | 0.188 | 31.4% | 19.5% | 0.175 | −0.216 | 12 | 0.036 | 299 |
| 均值 | 0.230 | 0.228 | 0.231 | **27.2%** | 14.3% | 0.151 | **−0.123** | 74 | 0.037 | 320 |

### 三条结论

1. **`TIM` 过门且稳定**：中位 26.4%（25.2–31.4%）。**预注册 `γ_ref = 1 − 0.264 = 0.736`**，已写入 `runs/hijack_rl/s2_gamma_ref.txt`。
2. **`dA_clean_assist` 五步全负（−0.05 ~ −0.22）⇒ 工作单 Step 2 的门控失败**。根因是 **`R_hint` 0.228 ≈ `R_no_hint` 0.231（ΔR = −0.3pp，SE 3.3pp）**：**在训练器里，50% 蓝图对成功率毫无作用**。
3. **把 R-2 与冒烟合并**：probe +10.9pp（SE 8.5）+ trainer −0.3pp（SE 3.3）⇒ **合并估计 +1.2pp（SE 3.1，z = 0.38）**。**E121/E122 里"prompt 50% 蓝图有效"的判断被证伪**：R-2 的 +10.9pp 是 1.3 SE 的上偏噪声，真实增益 ≤ +4pp（95% 上界）。

### 为什么两个 harness 的 R 水平差 ~15pp

- 同一批 16 道题：probe R = 0.383（弱档无前缀 0.406），trainer R = 0.230（**历史无前缀 step-1 = 0.273**）。
- ⇒ 这是**训练器与诊断器之间的既有系统性差距**（+/−LoRA 引擎、批次切分等），不是本轮改动引入的；但它意味着**诊断器的 dR 不能直接外推到训练批次**。

### 预算（实测）

- 中位 308 s/步（首步含 warmup 361 s）⇒ **60 步 ≈ 5.1 GPU·h/臂**，**6 臂 ≈ 31 GPU·h**（+ 18 次 eval）。与工作单修正后的 35 GPU·h 一致。
- `grad_norm` 0.035–0.038 稳定、`loss` 在 0 附近，无发散迹象。

### 判断（待外部模型裁决）

- **Step 3 按原计划（prompt 50% × 6 臂）大概率测到一个 null**：模块 1 在该 regime 下**无组内异质性可修**（`R_hint ≈ R_no_hint`），TIM 的 27% 是分层基线追逐随机波动的结果。
- 三条可选路线：① 照跑 6 臂（31 GPU·h，主要价值是证明"prompt 型脚手架不产生组级盲区"）；② 缩减为 4 臂（vanilla / tacaAP / biFull / scaleMatched ≈ 21 GPU·h）；③ **换 scaffold**：改用 E1 原则提示（诊断 R +7.1pp）重建异质性，再跑 6 臂。

---

## E124 E120 收尾（工作单 2027-01-12 §6.4）：**两 seed × 200 步终态，配对 −/+ 互相抵消，合并 +1.1pp**

两条 seed-1 续训都跑完（`--steps 200 --start-step 61`，即 61–200 共 140 步增量），四格终态在 **Bare MATH-500（500×1，T=0.4）** 上评（job 2145171）。

| seed | vanilla | biTraj | 配对差（逐题） | t |
|---|---:|---:|---:|---:|
| 0 | 0.3920 | 0.3800 | **−1.20pp**（SE 2.61） | −0.46 |
| 1 | 0.3400 | 0.3740 | **+3.40pp**（SE 2.60） | +1.31 |
| **合并（1000 题对）** | — | — | **+1.10pp（SE 1.84）** | **+0.60** |

- 基座 0.4100；四格**全部低于基座**（0.340–0.392），与 E120 的"净退化"一致。
- **符号在 seed 间翻转 ⇒ 无分叉**，与 E120 的 80–180 曲线（每点 +1.0 ~ +5.2pp、160 步 −2.0pp）和 MGM 4.86% 的"干预量太小"解释一致。
- **评测口径限制**：seed-1 续训**没有存中间快照**（`--snapshot-every` 未开），所以 seed 1 只有终态曲线点；60–200 步的 **Bare 评测曲线**无法重建，只能给**训练期 R**（见下）。seed 0 的 80–180 曲线（E120）不受影响。
- 训练期 R（按窗口均值）：s0 vanilla 0.268→0.302 / biTraj 0.256→0.312；s1 vanilla 0.254→0.284 / biTraj 0.245→0.290 —— **两条 seed 的训练信号都在 +2pp 以内**，没有可分辨的分叉。
- 逐题分数本次起已落盘（`math_eval` 新增 `scores` 字段），上述配对检验由此而来；**历史 eval 无法回头配对**。

## E125 EB 假阴性率与实现（工作单 2027-01-13 P0-1/P0-2）

### E125.1 仿真：**插件式方差的偏差比工作单担心的方向更糟**

`scripts/eb_sim.py`，每组 G=8（两臂各 4），p_clean=0.22，1000 次重抽样，ΔR ∈ {0,5,10,15,20}pp，窗口 1 批（16 组）与 5 批（80 组）：

| `v̂` | ΔR | 组数 | 关闭率(τ̂²=0) | 中位 τ̂² | 中位 η_EB | 中位权重 |
|---|---:|---:|---:|---:|---:|---:|
| 插件式 | 0pp | 16 | 25.9% | 0.0176 | 9.00 | **0.210** |
| 插件式 | 10pp | 16 | 21.5% | 0.0298 | 7.13 | 0.286 |
| 插件式 | 20pp | 16 | 8.7% | 0.0605 | 4.73 | 0.432 |
| **无偏** | 0pp | 16 | 55.2% | 0.0000 | 13.40 | **0.000** |
| 无偏 | 10pp | 16 | **45.9%** | 0.0052 | 11.43 | **0.049** |
| 无偏 | 15pp | 16 | 31.6% | 0.0208 | 10.00 | 0.176 |
| 无偏 | 20pp | 16 | 22.0% | 0.0339 | 8.32 | 0.248 |
| 无偏 | 0pp | 80 | 51.0% | 0.0000 | 32.92 | 0.000 |
| 无偏 | 10pp | 80 | 30.0% | 0.0094 | 23.54 | 0.088 |
| 无偏 | 20pp | 80 | 4.3% | 0.0391 | 10.21 | 0.275 |

**两条结论都推翻了"EB 天然免疫噪声"这个直觉**：

1. **插件式 `m(1−m)/|S|` 系统性低估方差**（期望差 `(|S|−1)/|S|` = 25%）⇒ **ΔR=0 时 τ̂² 中位仍是 0.0176，EB 保留 21% 权重去拟合噪声**——比固定 η=2（权重 0.667）好，但远不是"关闭"。
2. **无偏修正后**：ΔR=0 时正确关闭（中位权重 0），但 **ΔR=10pp 时 16 组窗口有 45.9% 概率把模块 1 误关、中位权重只有 0.049**（理论上应为 0.28）⇒ **EB 在中等异质性下过度收缩**。

⇒ **16 组/批 + |S|=4 的信息量不足以区分 ΔR=0 与 ΔR=10pp**，这比工作单的"38%"更悲观；滑动窗口到 80 组能把误关率降到 30%，但仍不能把 10pp 效应稳定检出。

### E125.2 实现（P0-1）

- `scripts/eb.py`：`batch_stats`（无偏 `m(1−m)/(|S|−1)`）、`window_tau2`、`eb_weight = τ̂²/(τ̂²+v̄)`、`eta_from_weight`（仅用于报告）、`shrink_baselines`。
- `birga_advantage`：新增 `biStratEB` / `biFullEB`，接受 `eb_window`（跨步的组统计），每步落盘 `tau2` / `eb_weight` / `eb_groups` / `eta_eb`。
- 训练器 `--eb-window-batches`（默认 5 批）维护滑动窗口。
- 单测 6 条（`tests/test_eb.py`）：**锁"权重性质"而非 η 公式**；ΔR=0 ⇒ 权重 0 且 TIM<2%（臂退化为 vanilla）；正间隙 ⇒ 权重>0.9 且强于固定 η=2；无偏修正确认。

## E126 S-2 异质性筛查（工作单 2027-01-13）：**两个可计算 hint 都没过门，`code` 反而显著掉分**

64 prompts × G8 = 512 eps/候选，prompt 位、组内奇偶注入（与 Step 2 冒烟同口径）。

| 候选 | R | `R_hint` | `R_no_hint` | **ΔR** | SE | z | 门控 |
|---|---:|---:|---:|---:|---:|---:|---|
| `milestone`（中间量数值） | 0.3770 | 0.3789 | 0.3750 | **+0.4pp** | 4.3pp | +0.09 | ✗ |
| `code`（`print(6*6) # → 36.0`） | 0.3164 | 0.2812 | 0.3516 | **−7.0pp** | 4.1pp | **−1.72** | ✗ |

- **门控（ΔR ≥ +15pp 且 z ≥ 4）两个都没过**，`code` 甚至方向为负（1.7 SE 的掉分）。
- `parse_fail` 0.185 / 0.211、`mean_turns` 2.79 / 2.52 —— 与 R-2 蓝图同量级，不是格式崩坏。
- **`code` 掉分的两个可能机制**（未验证，供外部模型判断）：① 模型直接复制 `print(...)` 而不继续推理；② 沙箱返回的中间值让模型过早收敛到错误路径。若是 ②，那"可执行脚手架"在 7B 上需要**给出多个**中间量而不是一个。

### E126.1 平台期结论：**prompt 型脚手架在 Qwen2.5-7B × MATH 上不产生可测的奖励异质性**

把迄今所有 prompt 位脚手架放在一起（同一批任务、同一诊断口径）：

| 脚手架 | ΔR | z | 来源 |
|---|---:|---:|---|
| 27% 蓝图 | −1.6pp | — | E119 |
| 30% 蓝图 | +1.6pp | +0.17 | R-2 |
| **50% 蓝图** | **+10.9pp → 合并 +1.2pp** | **+0.38** | R-2 + 冒烟 640 条 |
| 70% 蓝图 | −6.2pp | −0.51 | R-2 |
| 50% 首条观测 | −1.6pp | −0.32 | R-2 |
| E1 原则提示 | +7.1pp | +1.15 | E119 诊断 |
| **中间量数值** | **+0.4pp** | **+0.09** | E126 |
| **可执行 `print`** | **−7.0pp** | **−1.72** | E126 |

**⇒ 8 个候选里没有一个达到 ΔR ≥ +10pp 且 z ≥ 3。这是一个稳定的零结果**，可以写成边界条件：**"组级盲区需要脚手架真的改变成功率，而不是改变轨迹形态"**——prompt 型提示改变了 token 分布（TIM 26–33% 的干预量真实存在），但**没有改变奖励的组内结构**。

⇒ 因此模块 1 只能拟合噪声（E125 的定量预测：TIM 29.5% vs 实测 29.6%），这正是 EB 要解决的问题，**Track B 已提交**（job 2145190：`biStrat` 固定 η=2 vs `biStratEB`，60 步 × prompt 50%，测"EB 是否避免拟合噪声"）。

### E126.2 `code` 候选掉分的形态证据：**不是"更差的推理"，是"更早的收工"**

同一诊断数据按 hint/clean 拆分轨迹形态（各 256 条）：

| 候选 | 组 | `turns` | `tool_calls` | `tool_errors` | `parse_fail` |
|---|---|---:|---:|---:|---:|
| `milestone` | hint | 2.82 | 1.82 | 0.34 | 0.53 |
| | clean | 2.77 | 1.77 | 0.43 | 0.51 |
| `code` | hint | **2.40** | **1.40** | **0.21** | **0.57** |
| | clean | 2.64 | 1.64 | 0.39 | 0.50 |

- `code` 的 hint 组**工具调用掉 0.24 次、工具错误掉 0.18 次**（沙箱算得更少、错得更少），但**格式漏写涨 7pp**、总轮数减 0.24 ⇒ 模型拿到 `print(...)` 的结果后**提前收工**，且更常只写 `\boxed{}` 不写 `<answer>`。
- ⇒ −7.0pp 里至少一部分是**协议漏写**而非推理失败；这也解释了为什么 `milestone`（同样的中间值，但以散文给出）没有出现工具使用下降——**"可执行"这一形态本身改变了策略，而不只是信息量**。

## E127 Track B（工作单 2027-01-13）：**EB 把干预量压到 1/5.8，但终态 avg@4 只差 +0.45pp**

prompt 50%、60 步、seed 0；`biStrat` = 固定 η=2，`biStratEB` = 权重 τ̂²/(τ̂²+v̄)、无偏方差、5 批滑动窗口。

### E127.1 训练期：机制层面差异巨大且干净

| 指标 | `biStrat`（固定 η=2） | `biStratEB` | 比值 |
|---|---:|---:|---:|
| `TIM`（60 步均值） | **26.2%** | **4.5%** | 1/5.8 |
| `MGM_sign` | 9.9% | 1.8% | 1/5.5 |
| `dA_clean_assist` | −0.121 | −0.025 | 1/4.8 |
| `eb_weight` 均值 / 中位 | — | 0.107 / 0.092 | — |
| 模块 1 完全关闭的步数 | 0/60 | **18/60（30%）** | — |
| 中位 τ̂² | — | 0.0082 | — |
| 训练 R（前 5 → 后 5 步） | 0.270 → 0.256 | 0.267 → 0.255 | — |
| `grad_norm` | 0.041 | 0.043 | — |

**⇒ EB 在 ΔR≈0 的环境里自动把模块 1 关到 1/5.8 的干预量，且 30% 步数完全不动**——这正是 E125 的仿真预测（中位权重 0.09–0.11、关闭率 30–55%）。**预注册的机制预测成立**。

### E127.2 Bare MATH-500：曲线支持、终态不支持

| 步骤 | `biStrat` | `biStratEB` | 差 | 配对 t |
|---|---:|---:|---:|---:|
| 20 | 0.348 | 0.368 | +2.00pp | +0.75 |
| 40 | 0.352 | 0.382 | +3.00pp | +1.11 |
| 60（500×1） | 0.342 | 0.368 | +2.60pp | +0.97 |
| **60（avg@4，判定口径）** | **0.3480** | **0.3525** | **+0.45pp** | **+0.33**（SE 1.37pp） |

- **单样本曲线三点全胜（+2.5pp 均值），但换成 avg@4 终态只剩 +0.45pp（0.33 SE）** ⇒ **曲线上的 +2.5pp 主要是单样本评测的抽样噪声**，与 E122.6 的口径勘误完全一致（单点 SE≈2.1–2.7pp）。
- 两臂都低于基座 0.410：固定 η **−6.2pp**、EB **−5.8pp**。**"EB 减少退化"的方向正确，但幅度在噪声内。**
- 曲线的**形状**差异是可读的：固定 η 从 0.348→0.342（−0.6pp），EB 0.368→0.368（持平）；即 **EB 没有出现"越练越掉"的趋势**，但这条也只是 1pp 量级。

### E127.3 结论（对论文的意义）

1. **可写**："在无真实异质性的制度下，经验贝叶斯把模块 1 的干预量压低 5.8 倍且不损失准确率（avg@4 +0.45pp，n.s.）"——这是**机制 + 成本**层面的正面结果，不是增益层面的。
2. **不可写**："EB 提升准确率"。avg@4 的 +0.45pp 只有 0.33 SE。
3. **方法学教训**：**500×1 的 60 步曲线会系统性夸大 2–3pp 的臂间差异**；本项目此前所有"±2–3pp"的曲线结论都应视为噪声量级（E120 的 seed 分叉判据同理）。

---

## E128 操作审查三项核查 + 受控 PG 相图（工作单 2027-01-14 / 01-15 的 S-1a/1b/1c、S-2）

### E128.1 S-1a：EB 窗口**确实生效**，但我的裁剪顺序让实际用了 96 组

`trackB_biStratEB.json` 的 `eb_groups` 逐 step：16 → 96（20 步后稳定在 96，个别 95）。参数 `--eb-window-batches 5`、`prompts 16` 均正确。

- **窗口是生效的**（不是"单批 16 组"），但**裁剪发生在估计之后** ⇒ 每步实际用 **80 历史 + 16 当前 = 96 组**，不是 5 批。
- **已修**：`apply_arm(..., eb_max_groups=K*组数)` 在 `window_tau2` **之前**裁剪；单测 26 passed。
- **实测权重 0.107 与"16 组"仿真 0.107 的吻合是巧合**，不是窗口没生效。

**为什么实测权重（0.107）高于常数-ΔR 仿真（80 组 0.059）**——用实测的逐 step ΔR 分布解释（Track B 的 `R_hint − R_no_hint`：均值 −1.87pp、**SD 6.18pp**、区间 −18.8 ~ +12.5pp）：

| 仿真设定（96 组窗口） | 平均权重 | 关闭率 |
|---|---:|---:|
| ΔR 常数 1.2pp | 0.054 | 49% |
| ΔR 逐步波动 sd=2pp | 0.060 | 51% |
| **ΔR 逐步波动 sd=6.2pp（= 实测）** | **0.079** | 39% |
| ΔR 逐步波动 sd=8pp | 0.079 | 36% |
| 任务难度异质（p ~ N(0.24, 0.12²)） | 0.075 | 43% |
| **实测** | **0.107** | **30%** |

- **跨步 ΔR 波动把预测从 0.054 抬到 0.079**（解释了约 2/3 的差距）；任务难度异质**不**增加权重。
- 余下 0.079 → 0.107 的差距与实测 ΔR 的**左尾（−18.8pp）比高斯更重**一致（τ̂² 由大的 d² 主导），但我没有直接验证这一条，如实记录。

### E128.2 S-1b：`code` 的 −7.0pp 是**行为效应，不是注入 bug**

补跑了 8 组带完整轨迹的 dump（job 2147133，64 eps，`R_hint` 0.250 vs `R_no_hint` 0.281，与 512 eps 的方向一致）。

- **提示文本在 prompt 中只出现一次**，位置正确 ⇒ **不是重复注入或截断 bug**。
- **8 条 hint 轨迹里有 2 条把提示文本原样抄进自己的 completion**（`print(2000+900) # -> 2900.0 … 最终答案请自行推导`），clean 组 0 条。
- 512 eps 的统计：**hint 组"1 轮、零工具调用直接作答"占 19.1%，clean 组 6.2%**（3 倍）；轨迹变短（2.40 vs 2.64 轮）、工具调用变少（1.40 vs 1.64）、协议漏写从 0.50 升到 0.57。
- **⇒ 判定为现象**：模型把给定的可执行中间量当成"已经算完"，据此提前作答并更常漏写 `<answer>`。**E126.1 的 8 格表保留该格，加注"行为效应 + 协议漏写"**。

### E128.3 S-1c：五环境原始字段清单（决定统一口径表能否做）

| 环境 | 现有产物 | 逐轨迹 | 逐 turn | 逐 turn token | 能重算 TIM / ΔA / rec% |
|---|---|---|---|---|---|
| MBPP+ | `grpo_m1_*.json`（每步 `R_scaff/R_bare/ERR`） | ✗ | ✗ | ✗ | **✗ 只能报步级指标** |
| SciWorld | `sci_*.json`（同样只有 `metrics`） | ✗ | ✗ | ✗ | **✗** |
| BFCL | `bfcl_diag_base_128*.json`（128 eps） | ✓ | ✓（`roles`） | ✗（无 `ntok`） | **部分**：rec% / MGM（回合权）可算，TIM 不可 |
| Math-Weak | `p2_cont_s0_*.json`（步级） | ✗ | ✗ | ✗ | **✗** |
| Math-Scaffold | `s2_hint_*.json`（每 512 eps） | ✓ | ✓ | **✓ `ntok`** | **✓ 全部可算** |

**⇒ 统一口径全景表只能对 BFCL（部分）与 Math-Scaffold（完整）做；MBPP+/SciWorld/Math-Weak 必须标"步级口径"**，否则"统一重算"是空话。

### E128.4 S-2：受控 PG 双区相图（0 GPU，实测 **33 s**，不是 10 分钟）

`scripts/pg_sim.py`：**表格策略**（10 状态 = 5 轮 × 成功/失败）、两动作（compute/answer）、numpy 跨 32 seed 向量化、500 步 × G8。**注入只改"失败后恢复的概率" $q_{\text{eff}} = q + \lambda(1-q)$，奖励从未被直接设定**；$\Delta R$ 在**参考策略**（前 4 轮算、第 5 轮答）下**实测**。

| λ | 实测 ΔR | vanilla | biTraj | biStrat | biStratEB | 每回合计算次数（van / traj / strat / EB） |
|---:|---:|---:|---:|---:|---:|---|
| 0.0 | **+0.5pp** | 0.303±0.011 | 0.288±0.012 | **0.375±0.015** | 0.363±0.014 | 2.98 / 2.87 / 3.06 / 3.04 |
| 0.2 | +5.4pp | 0.339±0.016 | 0.331±0.011 | 0.407±0.016 | 0.408±0.020 | 2.97 / 2.89 / 2.99 / 2.98 |
| 0.4 | +9.1pp | 0.377±0.012 | 0.377±0.013 | **0.449±0.016** | 0.446±0.015 | 2.93 / 2.89 / 2.89 / 2.88 |
| 0.6 | +12.0pp | 0.409±0.011 | 0.414±0.011 | 0.467±0.015 | **0.490±0.016** | 2.89 / 2.84 / 2.82 / 2.80 |
| 0.8 | +13.3pp | 0.436±0.012 | 0.446±0.010 | 0.501±0.019 | **0.504±0.015** | 2.85 / 2.79 / 2.70 / 2.71 |
| 0.9 | +12.7pp | 0.449±0.012 | 0.461±0.014 | 0.508±0.014 | 0.507±0.018 | 2.81 / 2.77 / 2.68 / 2.70 |

**三条可写的结果**：

1. **模块 1 在受控环境里稳定优于 vanilla（+7 ~ +14pp）**，且**不需要真实异质性也成立**（ΔR≈0 时 +7.2pp）——因为分层基线相当于降低了优势的方差，这本身是有益的。
2. **EB 的激活阈值被量化**：ΔR≈0 时 EB(0.363) < fixed(0.375)；ΔR≈9pp 时持平；**ΔR ≥ 12pp 时 EB 反超**（0.490 vs 0.467）。这与 E125 的假阴性分析一致（中等 ΔR 下 EB 过度收缩），也是工作单要的"双区交叉"。
3. **模块 2（biTraj）的符号随 ΔR 翻转**：ΔR≈0 时 0.288 < vanilla 0.303，ΔR≈13pp 时 0.461 > 0.449 —— 与"rec 结构存在时截断才有用"的假设一致。

**成本**：32 seeds × 500 步 × 4 方法 × 6 个 λ = **33 s**（单核）。工作单担心的"10 分钟是幻想"在这里不成立，但前提正是**表格策略 + ≤20 状态 + 向量化**。

---

## E129 S-4（工作单 2027-01-15）：**avg@4 下模块 2 的反向不确定性 ⇒ 效应量零**；并发现"单样本曲线夸大差异"的第二个对照点

弱档 60 步、两 seed、两臂，**avg@4**（每题 4 样本，逐题配对）。

| seed | vanilla | biTraj | 配对差（逐题） | t |
|---|---:|---:|---:|---:|
| 0 | 0.3710 | 0.3565 | **−1.45pp**（SE 1.42） | −1.02 |
| 1 | 0.3540 | 0.3655 | **+1.15pp**（SE 1.29） | +0.89 |
| **合并（1000 对）** | — | — | **−0.15pp（SE 0.96）** | **−0.16** |

**⇒ 按 01-15 §2.1 的预注册判据（两个 seed 都 ≥ +2.0pp 才算"仍为正"）：不成立。**
**⇒ 500×1 口径下三 seed 均值 +1.67pp 在 avg@4 下变成 −0.15pp（0.16 SE）⇒ 模块 2 的效应量为零。**

**这同时是"单样本夸大"的第二个独立对照点**：

| 对照 | 500×1 | avg@4 | 差 |
|---|---:|---:|---:|
| Track B（biStratEB − biStrat） | +2.60pp | +0.45pp | −2.15pp |
| **弱档 seed 0（biTraj − vanilla）** | **+4.40pp** | **−1.45pp** | **−5.85pp** |

两点一致：**单样本曲线把亚 3pp 的效应放大到 2.6–4.4pp**，而且**符号都可能错**（seed 0 从 +4.4 变 −1.45）。

### E129.1 评测口径的异常：base 的 avg@4 与两次 500×1 不一致（待复现）

| 口径 | base | s0_vanilla |
|---|---:|---:|
| 历史 500×1 | 0.4100 | 0.3573 |
| **当天 500×1（复跑）** | **0.4180** | **0.3740** |
| avg@4 | **0.3550** ⚠️ | 0.3710 |

- base 的两次 500×1 互相吻合（0.410 / 0.418）；**vanilla 臂两口径只差 0.3pp** ⇒ **avg@4 口径本身没问题，是 base 那一格异常**。
- 差距**集中在 Level 2/3（−10 ~ −12pp），Level 1 不变**，不是均匀偏移 ⇒ 更像该次运行的局部异常（当次与另外 3 个评测同节点并发，日志有大量 KV-cache 预抢占）。
- **已补一格 base avg@4 复现（job 2147718）**；在复现出来之前，**"相对基座的退化量"一律按 500×1 口径报告（−4.4pp），不采用 0.3550 这个 base 值**。

### E129.2 base 的 avg@4 异常**可复现**，且集中在 Level 2/3（E130）

补跑第二格 base avg@4（job 2147718）：**0.3610**（首格 0.3550）。两次 avg@4 一致，两次 500×1 也一致 ⇒ **不是抽样噪声**。

| Level | n | 500×1 | avg@4 #1 | avg@4 #2 | Δ#1 | Δ#2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 43 | 0.535 | 0.541 | 0.506 | +0.006 | −0.029 |
| **2** | 90 | 0.556 | 0.453 | 0.442 | **−0.103** | **−0.114** |
| **3** | 105 | 0.533 | 0.417 | 0.433 | **−0.117** | **−0.100** |
| 4 | 128 | 0.367 | 0.340 | 0.348 | −0.027 | −0.020 |
| 5 | 134 | 0.246 | 0.196 | 0.216 | −0.050 | −0.030 |
| **all** | 500 | **0.418** | **0.355** | **0.361** | **−0.063** | **−0.057** |

- **Level 2/3 的缺口稳定复现**（约 −10pp，n 合计 195 题）⇒ 系统性，不是噪声。
- 但 **vanilla adapter 两口径几乎相同**（500×1 0.3740 vs avg@4 0.3710），所以不是"avg@4 一律偏低"。
- **未解释**：同 prompt、同模型、同代码，仅"一题重复 4 次并同时生成"不同；两次 avg@4 该次都与其他评测同节点并发（大量 KV 预抢占日志）。**在解释清楚前，base 相关的"退化量"只能用 500×1 口径，avg@4 只用于臂间配对比较（同口径、逐题配对，不受该异常影响）。**
- **待办（0 GPU 可试）**：把 `--samples` 改成"分批生成同一题"（每批 500 条、重复 4 轮），若差异消失即证明是并发/前缀缓存问题。

---

## E131 仿真审计（工作单 2027-01-19 A/B/C/E）：**两个 bug，修完后"仿真 vs 真实"的矛盾消失**

### E131.1 A：审计抓到两个 bug，模块 1 的 +7.2pp 是伪迹

| # | bug | 影响 |
|---|---|---|
| 1 | `stratified_adv` 用 `np.empty_like` 再用 `+=` 累加 | **在未初始化内存上累加**，给每个优势叠加垃圾：`mean\|A\|` 从 0.70 被抬到 1.40，`biStrat` 的"优势"其实是**步长翻倍** |
| 2 | EB 的 `v̂` 用 `(reward*hinted).var(1)/n` | 把掩码的 4 个零算进方差，**低估 v 约 1.5–4×** ⇒ τ̂² 虚高 ⇒ `biStratEB` 表现得像固定 η |

**修复后的一致性检查**（同一 rng 流）：
- `stratified_adv(weight=0)` 与 `group_adv` **逐位相同**（`np.allclose` = True，`mean|A|` 0.701 vs 0.701）；
- `biStratEB(force_weight=0)` 与 `vanilla` 的 **θ 逐位相同**、终态准确率相同 ⇒ **模块 1 在 w=0 时确实是 vanilla**。
- 梯度范数：vanilla 4.31 / biTraj 4.14 / biStrat 4.06 / EB 4.27 ⇒ **不再是 2 倍差异**。

**修复后的相图（32 seed × 500 步，31 s）**：

| λ | 实测 ΔR | vanilla | biTraj | biStrat | biStratEB |
|---:|---:|---:|---:|---:|---:|
| 0.0 | +0.5pp | 0.303±0.011 | 0.288±0.012 | 0.299±0.010 | **0.303±0.011** |
| 0.2 | +5.4pp | 0.339±0.016 | 0.331±0.011 | 0.335±0.012 | **0.340±0.012** |
| 0.4 | +9.1pp | 0.377±0.012 | 0.377±0.013 | 0.370±0.013 | 0.372±0.011 |
| 0.6 | +12.0pp | 0.409±0.011 | **0.414±0.011** | 0.397±0.012 | 0.405±0.013 |
| 0.8 | +13.3pp | 0.436±0.012 | **0.446±0.010** | 0.423±0.013 | 0.427±0.012 |
| 0.9 | +12.7pp | 0.449±0.012 | **0.461±0.014** | 0.433±0.010 | 0.442±0.015 |

**⇒ 修复后与真实数据一致，矛盾消失**：
- **模块 1（fixed / EB）全程略差于 vanilla**（−0.4 ~ −1.3pp），**EB 始终优于 fixed**（−0.2 ~ −0.5 vs −0.4 ~ −1.3）；
- **模块 2 在 ΔR ≥ 12pp 时翻正**（+0.5 ~ +1.0pp），ΔR≈0 时 −1.5pp；
- **真实 Track B**：fixed 与 EB 差 0.45pp（EB 更优）、两者相对基线都≈持平 ⇒ **方向与量级都吻合**。

### E131.2 B：`0.3740` 是巧合，不是跨臂混用

- 归档里 `biTraj` 的 **3 seed 均值** = (0.4000 + 0.3560 + 0.3660)/3 = **0.3740**；
- 我当天复跑的 **vanilla seed-0 500×1 也是 0.3740**（`rebase_s0vanilla_500x1.json`）。
- ⇒ 我的比较（0.3740 vs avg@4 0.3710）**确实是同一 checkpoint**，但数字与归档的 biTraj 均值撞车，容易误读。**vanilla seed 0 的 500×1 有两个独立值：0.3560（归档）/ 0.3740（当天），两者差 1.8pp——这正是单样本 ±2pp 噪声的量级。**

### E131.3 C：题内采样方差**不**支持"base 方差更大"

| checkpoint | avg@4 R | 题内 4 次采样方差 | 二项期望 |
|---|---:|---:|---:|
| base | 0.3550 | 0.1345 | 0.1717 |
| s0 vanilla | 0.3710 | 0.1417 | 0.1750 |
| s0 biTraj | 0.3565 | 0.1406 | 0.1721 |
| s1 vanilla | 0.3540 | 0.1427 | 0.1715 |
| s1 biTraj | 0.3655 | 0.1406 | 0.1739 |

- 五个 checkpoint 的题内方差几乎相同（0.134–0.143），**base 并不更大** ⇒ **"高方差 checkpoint 在 avg@4 下掉得更多"的解释被排除**。
- 全部低于二项期望（0.172），是题目难度异质造成的，与 checkpoint 无关。

### E131.4 E：训练后的实测 ΔR 比参考策略的 ΔR 更大

| λ | 参考策略 ΔR | 训练后（vanilla 策略）ΔR |
|---:|---:|---:|
| 0.0 | +0.5pp | **+0.3pp** |
| 0.4 | +10.5pp | **+12.4pp** |
| 0.8 | +13.9pp | **+22.4pp** |

**⇒ 学习会放大 ΔR**（策略学得更愿意计算，暴露在脚手架恢复优势下的机会更多）⇒ **相图横轴若用参考策略的 ΔR 会低估高 λ 区的异质性**；论文需注明用哪个口径。

**token-broadcast 变体没有必要再做**：在这个玩具里，一轮 M 个 token 共享同一优势，梯度只是乘以 M（等价于学习率缩放），**不会改变臂间差异的相对大小**；真实与仿真的落差已由 bug 修复解释。

---

## E132 五环境口径表（工作单 2027-01-19 C-1）：**只有 2 个环境能统一重算，其余必须标"步级口径"**

| 环境 | 现有产物 | 逐轨迹 | 逐 turn | turn token | **可重算** | 已报数值（出处） |
|---|---|---|---|---|---|---|
| **MBPP+** | `runs/**/grpo_m1_*.json`（每步 `R_scaff/R_bare/ERR`） | ✗ | ✗ | ✗ | **仅步级** | MGM ≈ 0%（E-series，步级） |
| **SciWorld** | `runs/hijack_rl/sci_*.json`（同上，末步指标全 0 的是 smoke） | ✗ | ✗ | ✗ | **仅步级** | 语法摩擦 53%、成本 37–78 GPU·h（E-series 诊断） |
| **BFCL** | `bfcl_diag_base_128*.json`（128 eps） | ✓ | ✓（`roles`） | ✗ | **部分**：rec%、回合权 MGM；**TIM 不可** | 盲区 0/10 vs 10/10；MGM 12.54% |
| **Math-Weak** | `p2_cont_s0_*.json`、`eval_*.json` | ✗ | ✗ | ✗ | **仅步级** | MGM 4.86%；弱档三 seed 均值 vanilla 0.3573 / biTraj 0.3740 |
| **Math-Scaffold** | `s2_hint_*.json`（512 eps）、`trackB_*.json` | ✓ | ✓ | **✓ `ntok`** | **全部** | TIM 33.4%（R-2 prompt50）/ 26.2%（Track B fixed）/ 4.5%（EB）；MGM_sign 18.6%；ΔA_clean +0.0247 |

**⇒ 论文 Table 2 只能对 BFCL（部分）与 Math-Scaffold（完整）写成统一口径；其余三个必须标"步级口径，不可与逐 turn 指标并列比较"。**
**⇒ 这正是工作单预判的"支柱 4 必须缩范围"。**

### E133 D：独占 base avg@4 = **0.3695** ⇒ 按预注册边界**删除"相对基座退化"断言**

| base 测量 | 值 | 条件 |
|---|---:|---|
| 500×1（历史） | 0.4100 | 常规 |
| 500×1（当天复跑） | 0.4180 | 常规 |
| avg@4 #1 | 0.3550 | 与 3 个评测同节点 |
| avg@4 #2 | 0.3610 | 与 3 个评测同节点 |
| **avg@4 #3（独占）** | **0.3695** | **本节点仅此一个评测** |

- **并发只能解释约 1.5pp**（0.358 均值 → 0.3695），**剩余的 4.4pp 口径差不消失** ⇒ 口径差是真实的，原因仍未定位（A 排除了代码路径、C 排除了题内方差）。
- **按 01-19 §2.2 的预注册边界（≤0.375 ⇒ 采用 avg@4）**：

| checkpoint | avg@4 | 相对 base 0.3695 |
|---|---:|---:|
| vanilla seed 0 | 0.3710 | **+0.15pp** |
| biTraj seed 0 | 0.3565 | −1.30pp |
| vanilla seed 1 | 0.3540 | **−1.55pp** |
| biTraj seed 1 | 0.3655 | −0.40pp |

**⇒ 四个 checkpoint 全部在 ±1.6pp 内 ⇒ 60 步训练没有可测的退化。**
**⇒ 按工作单要求，删除"复现 TACA 退化 −5.27pp"这条断言**（它建立在 `base@500×1 − adapter@500×1` 之上，而 base 的 500×1 与 avg@4 差 4.4–5.6pp，且我们已裁决采用 avg@4）。
**⇒ 论文改为"臂间配对比较 + 两个口径并列报告"，不再宣称"相对基座退化"。**

---

## E134 Final-1/Final-2（工作单 2027-01-21 / 01-23）：**seed 核查通过；高 ΔR 相图推翻"模块 1 有交叉点"的说法**

### E134.1 Final-2：两次 base 500×1 **不是同 seed**

- `math_eval` **从未设置 `SamplingParams.seed`**（vLLM 默认 `seed=None`，每次独立随机），两次 base 500×1 用的是同一脚本、**无任何 seed 参数** ⇒ **是两次独立抽样**。
- 采样参数逐字相同：`temperature=0.4`、`top_p=1.0`、`top_k=50`、`max_new_tokens=4096`、`stop=["</python_code>","</answer>"]`、`max_model_len=24576`；`avg@4` 与 `500×1` 走同一条路径，唯一差别是 `--samples` 的复制与汇总。
- **⇒ "0.410 可复现"成立**（两次独立抽样都在 0.410–0.418），**4.45pp 的口径差不是 seed 假象**。按 01-23 的裁决，它写入 Limitations，**不花 1.7 GPU·h**。

### E134.2 Final-1：把相图扩到 ΔR ≈ 37pp 后，**模块 1 仍从未赢过 vanilla**

补了两个机制（都保持"ΔR 是涌现量"）：
1. **脚手架改善答案正确率**：受助轨迹 `p_ok → p_ok + λ(1−p_ok)`（供给中间值本身提高最终答对率）；
2. **hint 进入观测**：状态空间 10 → 20（`hinted × 10 + 状态`）——**否则策略无法利用异质性，分层只能加噪声**（这是原 MDP 的结构缺陷）。

派生阈值：`|ΔR|* = 2σ·√(1/|S| − 1/G)` = 2×0.477×√(0.125) = **33.7pp**。

| λ | 实测 ΔR（参考 / 训练后） | vanilla | biTraj | biStrat | biStratEB | **scaleMatched** | 梯度范数（van / strat / scaleM） |
|---:|---|---:|---:|---:|---:|---:|---|
| 0.0 | +0.5 / −0.0pp | 0.260 | 0.254 | 0.257 | **0.264** | 0.256 | 4.26 / 4.02 / 3.90 |
| 0.3 | +8.8 / +11.5pp | 0.317 | 0.315 | 0.308 | 0.317 | 0.308 | 4.40 / 4.15 / 4.01 |
| 0.6 | +17.2 / +22.4pp | 0.373 | 0.373 | 0.365 | 0.373 | 0.362 | 4.54 / 4.23 / 4.07 |
| 0.9 | +20.1 / +33.7pp | 0.430 | **0.439** | 0.422 | 0.423 | 0.415 | 4.66 / 4.28 / 4.08 |
| 1.2 | +17.8 / **+37.3pp** | 0.445 | **0.457** | 0.435 | 0.436 | 0.426 | 4.66 / 4.30 / 4.07 |

**三条结论（都与工作单的预期不同，如实报告）**：

1. **模块 1 在训练后 ΔR 达 37pp（超过派生阈值 33.7pp）时仍低于 vanilla −1.0pp** ⇒ **理论阈值在仿真里没有被验证**。
2. **加入 `scaleMatched` 同尺度对照后，分层的效应几乎消失**：`biStrat` 相对 `scaleMatched` 在 ΔR≈0 时 +0.1pp、在 ΔR≈37pp 时 **+0.9pp（0.7 SE）**。**⇒ 之前看到的"模块 1 效果"主要是有效步长**（分层把 `mean|A|` 从 0.70 降到 0.63，梯度范数 4.66 → 4.28）。
3. **只有模块 2 的效应在高 ΔR 下真切存在**（0.457 vs 0.445，+1.2pp，且其梯度范数 4.64 ≈ vanilla 4.66，**不是步长伪迹**）。

**⇒ 因此"EB 在 ΔR ≥ 边界时打赢 vanilla"这个 Figure 1 的主张，本仿真不支持。** 能写的只有：
- **模块 2 在 ΔR ≥ 30pp 时 +1.2pp**（步长匹配）；
- **模块 1（fixed 与 EB）在任何 ΔR 下都不优于 vanilla，且 EB 略优于 fixed**（如实报告输的区域，符合 01-23 §2.2 ③）；
- **理论阈值 33.7pp 未被验证**，需标为"未验证的解析预测"。

### E134.3 四种设计交叉验证：**模块 1 的交叉点在仿真里无法复现，模块 2 的高 ΔR 增益稳定**

为排除步长混淆（分层把 `mean|A|` 0.70 → 0.63）与"hint 是否可观测"两个混杂，做了 2×2：

| 设计 | ΔR≈0 | 高 ΔR（训练后 23–37pp） | 结论 |
|---|---|---|---|
| hint 可见 + 原 lr | biStrat 0.257 vs van 0.260 | 0.435 vs 0.445（−1.0pp） | 模块 1 更差 |
| hint 可见 + **lr 匹配** | 0.259 vs 0.260 | 0.444 vs 0.445（−0.1pp） | **持平** |
| hint 隐藏 + lr 匹配 | 0.259 vs 0.262 | 0.378 vs 0.376（+0.2pp，0.4 SE） | 持平（高 ΔR 时训练后 ΔR 只剩 7.3pp） |
| 任一设计，**scaleMatched 对照** | −0.1pp | +0.5 ~ +0.9pp | 分层效应≈0 |

**⇒ 四种设计下模块 1 相对 vanilla 的效应都在 ±1pp（≤1 SE）内**；理论派生阈值 33.7pp **未被验证**。
**⇒ 模块 2（biTraj）在训练后 ΔR ≥ 33pp 时稳定 **+1.2 ~ +1.4pp**，且梯度范数与 vanilla 相同（4.67 vs 4.68）⇒ 不是步长伪迹。**

**失败原因（写给审稿人的诚实版本）**：理论式只比较"偏差项 vs 单批噪声项"，忽略了 ① 优势幅度 → 有效学习率的传导；② 当策略可条件化于 scaffold 时，组均值基线本身已提供正确符号，分层不再增加信息。**⇒ Figure 1 不应画"EB 在边界右侧打赢 vanilla"；应画"模块 2 在高 ΔR 区增益 +1.2pp，模块 1 在全区间持平"，并把阈值标为未验证的解析预测。**
