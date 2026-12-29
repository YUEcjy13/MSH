# 2026-12-29h（执行 Gemini v7.3）：**Table 1 核实通过**——我们的 5.0% 其实略高于 FEEs 的 3.90%；5 项改动已实现并推

> 基线 `6942dd2`。**本轮推送：`hijack_grpo_sciworld.py`（Gemini v7.3 要求的全部 5 项）+ 4 个新单测（89 passed, 3 skipped）。**
> **集群可直接开跑：子任务 A（KL 冒烟）+ 子任务 B（16 prompts × 1 步体检）。**

---

## 0. Gemini 的关键事实纠正：**我核实通过**

Gemini 指出 FEEs Table 1 的 `23.58%` 是 **5 子集总平均**，SciWorld 单项只有 **`3.90%`**。我查了原文（第 6 页 Table 1）：

| Model | Base | Long Context | Miss Func | Miss Param | **SciWorld** | **Average** |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-4B** | 35.00 | 28.00 | 27.00 | 24.00 | **3.90** | **23.58** |
| GRPO + Standard | 58.00 | 52.00 | 34.00 | 32.00 | 28.91 | 40.98 |
| GRPO + Enriched | 68.00 | 46.00 | 43.00 | 30.00 | 34.38 | 44.27 |
| DAPO + Enriched | 71.00 | 50.00 | 45.00 | 34.00 | 39.06 | 47.81 |
| GSPO + Enriched | 54.00 | 40.00 | 37.00 | 22.00 | **39.84** | 38.57 |
| **Qwen3-8B** | 35.00 | 24.00 | 30.00 | 25.00 | **21.88** | 27.18 |

**验算：(35.00+28.00+27.00+24.00+3.90)/5 = 117.90/5 = 23.58 ✓ 完全吻合。**

**⇒ Gemini 是对的。SciWorld 单项基线只有 3.90%，我们的 `eval_R = 0.05`（5.0%）其实略高于它。**
**⇒ 我原计划的 Step 3b（40 分钟"查清 5% vs 23.58% 的差距"）是在追一个不存在的差距——已取消。**

**这同时解释了我们观察到的 `frac_degenerate_groups = 1.0`**：初始裸跑成功率只有 ~4%，绝大多数任务 0/8 全错。

**新增的两条可用信息**：
- **Qwen3-8B 的 SciWorld 基线是 21.88%（4B 的 5.6 倍）** ⇒ 若 4B 无法产生混合组，8B 是备选（但显存更紧）。
- **4B 训后 SciWorld 可到 28.91%（GRPO+Standard）~ 39.84%（GSPO+Enriched）** ⇒ 说明 200 步训练确实能把信号拉起来。

---

## 1. 已实现的 5 项（Gemini v7.3 §Q1/§2.2 要求）

### 1.1 `--action-after-think`（默认开）+ `--upstream-parser`（回退）

Gemini 要的开关名已实现，两者指向同一个 `dest`，可互换使用。

### 1.2 `action_before_think_frac`（**直接统计量**，Gemini 明确要求）

**与 `reading_differs_rate` 不同**：前者是"第一个 `<action>` 出现在 `</think>` 之前"，后者是"两种读法给出不同动作"。两者都落盘。

### 1.3 `</think>` 未闭合 → parse failure

**但我对 Gemini 的措辞做了一处收紧，理由如下：**

Gemini 写"若 `</think>` 未闭合，则按解析失败处理"。**但"完全没有 `<think>`"和"`<think>` 开了没闭合"是两种不同情形**：

| 情形 | 我的处理 | 理由 |
|---|---|---|
| **完全没有 `<think>`**（模型跳过了推理） | **保留动作**，`no_think=True` | **上游就是这样**：`projection.py` 照常 `processed_actions.append(extracted_action)` 传给环境，只把 `valids[i]` 置 0。若也当 parse failure，会把真实动作换成尾部垃圾 ⇒ **比上游更差** |
| **`<think>` 开了但没闭合**（截断） | **parse failure** | 推理没写完，任何 `<action>` 都在推理块内 ⇒ 是引用不是承诺 |

**⇒ 只有后者按 Gemini 的要求处理。** 单测 `test_unclosed_think_is_a_parse_failure_by_default` / `test_unclosed_think_can_fall_back_to_upstream`（`--allow-unclosed-think` 可关）钉住。

### 1.4 `R_train_hint` / `R_train_no_hint`（Gemini §2.2 第 4 项）

**验证 V8 的 hint 是否真的制造了组内结果异质性**——这是分层基线能否起作用的前提。同时落盘 `n_hint_traj` / `n_nohint_traj`。

### 1.5 等价性单测

| 测试 | 断言 |
|---|---|
| `test_reading_is_a_strict_generalisation_of_upstream` | 不引用时两读法**逐字相同** |
| `test_action_before_think_is_reported_directly` | 引用时 `before=True, agree=False`；不引用时 `before=False, agree=True` |
| `test_unclosed_think_is_a_parse_failure_by_default` | 截断 ⇒ `has_tag=False` |
| `test_unclosed_think_can_fall_back_to_upstream` | 开关可回退 |

**`tests/` 89 passed, 3 skipped**（3 个 KL 测试需真 torch，本地跳过，集群已验）。**正反序都跑过，无污染。**

**行为核对表**：

| 输入 | 取出动作 | tag | agree | before_think |
|---|---|---|---|---|
| 引用示例 | `go hallway`（真实） | ✅ | ❌ | ✅ |
| 不引用 | `open door` | ✅ | ✅ | ❌ |
| 无 `<think>` | `look around`（保留） | ✅ | ✅ | ❌ |
| `<think>` 未闭合 | 尾部 | ❌ | ✅ | ✅ |
| 无 `<action>` 标签 | 尾部 | ❌ | ✅ | ❌ |

---

## 2. 采纳 Gemini 的门控（微调一处判据名）

| 诊断结果 | 判据 | 动作 |
|---|---|---|
| ✅ **PASS** | **`frac_mixed_groups ≥ 0.25`**（16 组里至少 4 组混合）**且** **`R_train_hint > R_train_no_hint`** | ① 我同步写 `birga_advantage.py`；② 启动 **C1-Probe（V7 vs V8，60 步，`eval-n=64`，`test_freq=5`）** |
| 🛑 **FAIL** | 修完解析器后 16 prompts 下 `frac_mixed_groups < 0.25` | **立刻停机汇报**，评估 Gemini 的两条退路：① **BFCL v4**（基线 24–35%，无 0/8 悬崖）；② **TIR-Math**（TACA 主场，1000+ 评估题） |

**我加一个中间分支**（Gemini 未覆盖）：

| 情形 | 动作 |
|---|---|
| `frac_mixed_groups ≥ 0.25` **但** `R_train_hint ≈ R_train_no_hint` | **不是 PASS。** 说明 hint 没制造结果异质性 ⇒ V8 的"组内异质"只体现在文本上、没体现在奖励上 ⇒ **分层基线无对象可分**。需先查 V8 hint 是否生效（`hint_turn_frac`） |

---

## 3. 【我提请注意】60 步可能太短

**FEEs 用 200 步把 SciWorld 从 3.90% 拉到 28.91%。我们的探针是 60 步。**

**⇒ Fig.6 的"sharp plunges and sudden spikes"是中程现象；60 步时模型可能还在 5–10%，病灶尚未出现。**

**⇒ 后果：若 60 步看不到震荡，**不能**判"没有病灶"，只能判"60 步内没出现"。**
**⇒ 建议 C1-Probe 跑满 60 步并报完整曲线；若曲线平稳延长到 120–150 步再判。**（200 步 × 16 prompts ≈ 160 GPU·h，先不承诺。）

---

## 4. 执行指令（集群可直接开跑，总预算 ≤ 1.2 GPU·h）

### 子任务 A：KL 冒烟（≈5 min）

```bash
python -m scripts.hijack_grpo_sciworld \
  --model $MSH/model/Qwen3-4B-Thinking-2507 \
  --env-name sciworld_diversev8 --steps 2 --prompts-per-step 4 --g 8 \
  --max-steps 15 --eval-every 99 --eval-n 4 --max-new 4096 \
  --out runs/hijack_rl/sci_kl_smoke.json
```

**核验**：`kl_loss` / `policy_loss` / `grad_norm` 均为有限值、无 NaN/Inf、无 OOM；**报 KL 与 policy loss 的量级比**（预期 KL $O(10^{-3}\text{–}10^{-1})$，不应压倒 policy loss）。

### 子任务 B：16 prompts × G8 单步体检（≈0.8–1.0 GPU·h）

```bash
python -m scripts.hijack_grpo_sciworld \
  --model $MSH/model/Qwen3-4B-Thinking-2507 \
  --env-name sciworld_diversev8 --steps 1 --prompts-per-step 16 --g 8 \
  --max-steps 15 --eval-every 1 --eval-n 20 --max-new 4096 \
  --out runs/hijack_rl/sci_c1diag_16p.json --smoke
```

**必须报的 9 个量**（全部已落盘）：

| # | 字段 | 判据 |
|---|---|---|
| 1 | **`frac_mixed_groups`** | **≥ 0.25（生死线）** |
| 2 | `frac_degenerate_groups` | 记录 |
| 3 | **`R_train_hint` vs `R_train_no_hint`** | **hint > no_hint（确认异质性）** |
| 4 | `action_before_think_frac` | 引用问题的真实严重度 |
| 5 | `reading_differs_rate` | 两种读法的分歧率 |
| 6 | `parse_fail_rate` / `env_rejected_rate` | 修完解析器后应明显下降（`env_rejected` 上轮 0.221） |
| 7 | `hint_turn_frac` | **∈ [0.05, 0.30]** |
| 8 | `A_hint` vs `A_no_hint` / `A_err` / `A_rec` | 优势倾斜幅度与双边投影理论触发率 |
| 9 | **128 episodes 墙钟耗时** | 反推 60 步 C1-Probe 的真实 GPU·h |

**可选（Gemini 建议，我同意）**：同一次跑里加一组 `--max-new 2048`，比较退化组比例与耗时。
**理由**：若 `2048 + 修好的解析器` 已足够，后续训练成本可降 35–40%。
**但注意**：2a 显示 2048 下只有 60% 能闭合 `</think>`，**修解析器救不了截断**——所以 2048 大概率不够，测一次确认即可，不必投入更多。

---

## 5. C1-Probe 配置（子任务 B PASS 后）

| 项 | 值 | 来源 |
|---|---|---|
| 模型 | `Qwen3-4B-Thinking-2507` | 论文 §Implementation |
| lr | **1e-6** | `run_sciworld.sh:40` |
| KL | **use_kl_loss=True, coef 0.01, low_var_kl** | `run_sciworld.sh:44-46` |
| 训练采样 | T=1.0 | verl 默认 |
| **评估采样** | **T=0.4 + do_sample** | `run_sciworld.sh:57-58` |
| `test_freq` | **5** | `run_sciworld.sh:78` |
| **`eval-n`** | **64**（探针）/ **128**（C2 正式） | Gemini v7.3 Q4 |
| `max_new` | **4096**（**与 `run_sciworld.sh` 的 1024 是偏差，必须写明**） | 2a 实测 |
| `prompts_per_step` | **16**（对齐 FEEs） | 论文 |
| 步数 | 60（曲线平稳则延到 120–150） | 见 §3 |

**病灶门控**（沿用 Gemini v7.2）：
- **(a) 震荡** $\sigma_\Delta(\text{Arm2})/\sigma_\Delta(\text{Arm1}) \ge 1.5$ 且 seed 同向；
- **(b) 信用** `A_err > +0.10` 或 `A_rec < −0.15`，触发步数占比 ≥30%；
- **(c) 性能** 平均差 ≤ −3.0pp 且 ≥70% 评估点同向。

**⚠️ 若 60 步三项全不成立，**不要判"没有病灶"——按 §3 延长到 120–150 步再判。**

---

## 6. 我已做 / 不做

**已做并推送**：Gemini v7.3 要求的 5 项全部实现 + 4 个新单测（89 passed）。
**不做**：`birga_advantage.py` 仍不写——**等子任务 B 的 `frac_mixed_groups ≥ 0.25` 与 `R_train_hint > R_train_no_hint` 双双通过后再写**。

---

## 7. 请集群回复

1. **子任务 A 的 KL / policy loss 量级比**（≈5 min）；
2. **子任务 B 的 9 个量**（最高优先，≈1 GPU·h）；
3. 可选：`--max-new 2048` 的对照（退化组比例 + 耗时）；
4. **若 FAIL，按 §2 的中间分支先判是"没有混合组"还是"hint 没制造异质性"——这两者的处置完全不同。**

**关键判断**：Gemini 的 Table 1 纠正**直接省掉了我原计划的 40 分钟**，而且它把"我们的绝对水平对不对"这个焦虑变成了"我们的水平其实略高于官方基线"。

**这一轮之后，SciWorld 移植累计抓出七处与上游不一致**（`max_new`、模型、合法性判据、贪心评估、KL loss、`max_thinking_budget`、解析口径），**其中四处是我引入或误判的**。

**它们的共同特征仍然是：不报错，只是让实验安静地给出一个看起来合理的 null。**
