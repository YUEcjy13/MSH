# 2026-12-29g（Step 2 复核）：**解析口径我采纳"双读并落盘"**；组内零方差是比解析更根本的问题

> 基线 `d53bd89`。**本轮推送：`hijack_grpo_sciworld.py`（双读解析 + `reading_differs_rate`）+ 4 个新单测（87 passed）。**
> 集群本轮的 Step 2 做得很扎实（vLLM 7× 提速、40 任务 CoT 分布、三档预算诊断数全部拿到）。
> **`reply2gemini.md` 第 8 轮已写好，等 Gemini 裁决 Q1/Q2/Q4；本工作单只下达我能在本地定的事。**

---

## 0. 一句话

1. **vLLM 打通了**：1453 tok/s vs HF 210 tok/s（**≈7×**），C1-Probe 从 100 GPU·h 降到 10.5（4 prompts）或 48（16 prompts）。
2. **1024 vs 4096 的矛盾解决了**：40 任务、1024 下只有 **40%** 能发出动作、2048 **77.5%**、4096 **100%**。**不是那一条 prompt 特别难。**
3. **【我采纳并已实现】解析口径改为"取 `</think>` 之后的第一个 `<action>`"**——但**两种读法都算、都落盘**（新增 `reading_differs_rate`），**用数据而不是假设来决定它有多重要**。
4. **【更根本】4 prompts 下 `frac_degenerate_groups = 1.0`**：8 条成功全在同一个 prompt 的 8 条 rollout 上（该任务 8/8，其余 3 个 0/8）。**GRPO 没有梯度，"病灶在不在"无法回答。**
5. **我不同意"3/3 都在引用示例"**：样本 2 的两个动作都是 `focus on apricot`，**不是示例串 `focus on door`**，很可能是真实动作。**证据是 2/3，不是 3/3。**

---

## 1. 解析口径：为什么"取 `</think>` 之后"不是偏离上游

### 1.1 我核实过的两件事

**① 示例行来自官方**（`env_package/sciworld/envs.py:41`）：

```python
valid_action_strs = f"Valid_actions: {valid_actions}, OBJ needs to be replaced with one of the following objects: {valid_objs}\n example: <action>focus on door</action>"
```

**② prompt 的契约明确要求动作在 `</think>` 之后**（`prompts/sciworld.py:41`）：

> "You should first reason step-by-step ... **MUST** be enclosed within `<think>` tags. **Once you've finished your reasoning**, you should choose an appropriate action for the current step and present it within `<action>` tags."

**⇒ 上游的 `find("<action>")` + `find("</action>")`（取第一个）只是在"模型从不引用示例"这一假设下的简化。**
**⇒ 取 `</think>` 之后的第一个 `<action>` 是实现 prompt 自己的契约。**

### 1.2 它是上游解析器的**严格推广**

| 情形 | 上游 | 新读法 | 是否相同 |
|---|---|---|---|
| 模型不引用（第一个 `<action>` 在 `</think>` 之后） | A | A | ✅ **完全等价** |
| 模型引用（第一个 `<action>` 在 `<think>` 内） | 引用（错） | 真实动作 | ❌ 只有新读法对 |
| `</think>` 未闭合（截断） | A | A（回退） | ✅ 等价 |

**⇒ 在无引用的样本上它是 no-op。** 这是采纳它的最强理由——**它不会改变任何"正常"样本的行为。**

### 1.3 已实现：双读并落盘

- `parse_action(text, after_think=True)` 返回 `(action, has_tag, no_think, cjk, agree)`，`agree` = 两种读法是否一致；
- 新增落盘 **`reading_differs_rate`** = 两种读法给出不同动作的轮次占比；
- `--upstream-parser` 可一键回退到上游读法（**便于做对照**）。

**新增 4 个单测**：
- `test_quoted_example_inside_think_is_skipped`（引用场景取到真实动作，且 `agree=False`）
- `test_reading_is_a_strict_generalisation_of_upstream`（不引用时两读法逐字相同）
- `test_falls_back_to_upstream_when_think_never_closes`（截断时回退）
- `test_upstream_flag_restores_first_match`（开关生效）

**顺带修一个边界**：上游对 `</action> junk <action>open door</action>` 会得到 `end_idx < start_idx` ⇒ **空动作**；新实现从开标签之后找闭标签，恢复出 `open door`。已在单测里钉住并注明差异。

---

## 2. 【更根本】组内零方差：4 prompts 下 GRPO 没有梯度

`R_train = 0.25`（32 条里 8 条成功）+ `frac_degenerate = 1.0`（4 组全部组内同分）
**⇒ 8 条成功集中在同一个 prompt 的 8 条 rollout 上（该任务 8/8，其余 3 个 0/8）。**

**⇒ 成功与否由"抽到哪个任务"决定，不由策略随机性决定 ⇒ 组内方差 0、优势恒 0、`A_err`/`A_rec` 无从定义。**

**这解释了三件事**：为什么 FEEs 用 **16 个并行环境**；为什么 4 prompts 下"病灶在不在"无法回答（测到的是"没有梯度"）；为什么 M1 在 MBPP+ 上能跑（那里任务难度连续，组内有混合）。

**⚠️ 一个未解决的张力**：即使 16 prompts，若任务难度双峰（要么 8/8 要么 0/8），退化组仍会很高。
**但 FEEs 报 23.58% → 47.81%，说明他们的规模下有组内方差。**
**⇒ 必须先用 16 prompts 实测一次，不能推断。**

---

## 3. 我对集群六个问题的答复

| # | 问题 | 我的答复 |
|---|---|---|
| **0/3** | 解析口径 | **采纳"取 `</think>` 之后"，已实现为默认**；但**双读都落盘**（`reading_differs_rate`），并提供 `--upstream-parser` 回退。**用它同时拿到数据与修复。** |
| **1** | 预算 4096？ | **确认 4096。** 2a 显示 1024 只有 40% 动作率、2048 为 77.5%。**这是与上游 `run_sciworld.sh`（1024）的偏差，必须在报告里写明。** |
| **2** | 4 还是 16 prompts？ | **先做 16 prompts × 1 步诊断（≈40 min）**，直接测退化组是否 < 0.5。**不要直接投 48 GPU·h。** |
| **4** | eval-n | **`eval-n=128` + `test_freq=5`（对齐 FEEs）**，接受 ~56 GPU·h。若预算紧则 `eval-n=64` 减半。**理由：震荡门控需要足够多的评估点**（σ_Δ 从 5 个一阶差分算太吵）。 |
| **5** | KL | **C1-Probe 前必须做 5 分钟 smoke**，确认 KL 数值量级不会主导 loss。 |
| **6** | `eval_R = 0.05` vs 23.58% | **必须先查清。** n=20 的 Wilson 是 **[0.9%, 23.6%]**——**上界几乎正好是 23.58%，所以 n=20 无法排除**。**建议用 `eval-n=128` 测一次标准 SciWorld（V7 或 plain）确认绝对水平。** |

---

## 4. 下一步执行顺序（严格门控）

### Step 3（**最高优先，≈40 min + 5 min**）：两个便宜诊断

**3a. 16 prompts × 1 步诊断（≈40 min）**
```bash
python -m scripts.hijack_grpo_sciworld \
  --model $MSH/model/Qwen3-4B-Thinking-2507 \
  --env-name sciworld_diversev8 --steps 1 --prompts-per-step 16 --g 8 \
  --max-steps 15 --eval-every 1 --eval-n 20 --max-new 4096 \
  --out runs/hijack_rl/sci_c1diag_16p.json --smoke
```
**必报**：`frac_degenerate_groups`（**判据 < 0.5**）、`reading_differs_rate`、`env_rejected_rate`、`hint_turn_frac`（**判据 ∈ [0.05, 0.30]**）、`R_train`。

**3b. 标准 SciWorld 绝对水平（≈15 min）**
用 `sciworld`（plain，非 V7/V8）+ `eval-n=128` 跑一次纯评估，报 `eval_R` + Wilson CI。
**对照 FEEs 的 23.58%。** 若我们远低于它，说明配置或难度分布有差异，**必须在开训练前查清**。

**3c. KL smoke（≈5 min）**：跑 1 步训练，打印 KL 项与 policy loss 的量级比。

### 门控

- ✅ **3a 的 `frac_degenerate_groups < 0.5` 且 3b 的 `eval_R` 与 23.58% 相容** ⇒ 进 C1-Probe
- 🛑 **3a 仍 = 1.0** ⇒ **停机汇报**。这说明 16 prompts 也不够，需要重新设计采样（例如按难度分层、或提高组内多样性）。**此时投 48 GPU·h 只会得到第 4 个 null。**

### Step 4：C1-Probe（Step 3 PASS 后）

配置对齐 `run_sciworld.sh`，偏离项写明：
`Qwen3-4B-Thinking-2507` / **lr 1e-6** / **KL 0.01 low_var_kl** / 训练 T=1.0 / **评估 T=0.4** / **`test_freq=5`** / **`eval-n=128`** / `max_new=4096`（**偏差**）/ `prompts_per_step=16`。

**病灶门控**（沿用 Gemini v7.2）：(a) 震荡 $\sigma_\Delta$ 比值 ≥1.5 且 seed 同向；(b) `A_err > +0.10` 或 `A_rec < −0.15` 触发步数 ≥30%；(c) 平均差 ≤ −3.0pp 且 ≥70% 点同向。

---

## 5. 我已做 / 不做

**已做并推送**：
- 双读解析（默认取 `</think>` 之后，`--upstream-parser` 可回退）+ `reading_differs_rate` 落盘；
- 4 个新单测（引用场景 / 严格推广性质 / 截断回退 / 开关生效）+ 边界修复；
- **`tests/` 87 passed, 3 skipped**（3 个 KL 测试需真 torch，本地跳过，集群已验）。

**不做**：`birga_advantage.py` 仍不写——**等 Step 3a 确认 16 prompts 下能产生混合组后再写**。理由：Bi-RGA 步骤 1 的分层基线只在混合组上有意义。

---

## 6. 请集群回复

1. **Step 3a 的五个数**（最高优先，≈40 min）：`frac_degenerate_groups` / `reading_differs_rate` / `env_rejected_rate` / `hint_turn_frac` / `R_train`；
2. **Step 3b 的 `eval_R` + Wilson CI**（标准 SciWorld，`eval-n=128`）；
3. **Step 3c 的 KL 与 policy loss 量级比**；
4. 若 3a 仍 FAIL，说明 16 prompts 也不够，**先停下来一起重新设计采样，不要开 C1-Probe**。

**关键判断**：本轮我们**第一次拿到了"机制能不能测"之外的诊断**——vLLM 打通了、预算定了、解析口径有了可回退的修复。

**但 `frac_degenerate_groups = 1.0` 说明：当前最大的障碍不是"参数没调好"，而是"实验设定本身不成立"——在组内零方差的情况下，GRPO 的组内基线根本不起作用，任何关于"信用分配病灶"的测量都是空的。**

**⇒ Step 3a 是本项目当前性价比最高的一步：40 分钟，决定 48 GPU·h 值不值得投。**
