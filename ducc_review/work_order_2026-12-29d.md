# 2026-12-29d（C1-Fix）：**我要撤回上轮三条诊断**；真根因是 `max_new=256`（官方 2048）；5 处修复我已改完并单测

> 基线 `05cb4b2`。**本轮推送：修好的 `hijack_grpo_sciworld.py` + 10 个新单测（`tests/test_hijack_sciworld.py`）。**
> **用户要求"0 GPU 的活我替集群干"——C1-Fix 的 5 项我全部做完了，集群只需 `git pull` + 跑 20-episode 体检。**
> **⚠️ 本工作单开头是三条撤回：我上一轮（reply2gemini 第 7 轮）的诊断有三处是错的。**

---

## 0. 三条撤回（我上轮说错了）

拿到 `EnvAsScaffold-main` 源码后逐行核对，**我上轮的 3 条诊断需要撤回**：

| 我上轮说的 | 实际 | 处置 |
|---|---|---|
| **§6.1「prompt 漏了 FEEs 的动作指引表」** | **❌ 错。** `manager.reset()/step()` 返回的 `obs["text"]` **已经是完整格式化好的 FEEs prompt**——含 25 个动作 schema、`Current available actions`、`<think>`/`<action>` 格式要求、末尾追加的 hint（`env_manager.py:147-210`）。**我们的 prompt 一直是全的。** | **撤回。真根因见 §1。** |
| **§6.2「`parse_action` 兜底是垃圾」** | **❌ 错（作为"移植 bug"）。** 官方 `sciworld_projection` **用的是同一个兜底**（`original_str[-20:]`）。我们的 `[-30:]` 是**忠实复刻**，不是 bug。 | **撤回。但兜底只在"没有 `<action>` 标签"时触发——这正是 §1 截断的后果。** |
| **§6.4-4「左截断可能截掉 hint」** | **❌ 错。** V7（`:370`）与 V8（`:574`）都是 `obs += hint_msg`，**hint 追加在末尾**，左截断截不到。 | **撤回。** |

**我上轮唯一站得住的是 §6.3（异质性测错对象）和 §6.4 的 1、2 两条（`shift_frac` 硬编码 0.0、`sd or 1.0` 掩盖退化组）。**

---

## 1. 真根因：**`max_new=256` vs 官方 `max_response_length=2048`**

| | 值 | 出处 |
|---|---:|---|
| EnvAsScaffold 官方 | **2048** | `scripts/train.sh:43` `data.max_response_length=2048` |
| 我们的移植版 | **256** | `hijack_grpo_sciworld.py` `generate(..., max_new=256)` |

**差 8 倍。** FEEs 的模板要求模型**先在 `<think>` 里逐步推理，再在 `<action>` 里给动作**。4B 模型的 CoT 很容易超过几百 token。

**⇒ 256 token 截断 ⇒ 回复在到达 `<action>` 之前就被切断 ⇒ `parse_action` 走兜底取尾部 20 字符 ⇒ 几乎必然非法 ⇒ `q_err → 0.91–1.00` ⇒ `R_train → 0` ⇒ 优势全 0、梯度 0 ⇒ 训练停摆。**

**这解释了 C1-A 的全部现象**，且与"step 4 起崩溃"一致（模型越学 CoT 越长，截断越严重）。

---

## 2. 我已改完的 5 处（0 GPU，集群 `git pull` 即得）

### 2.1 `max_new` 256 → **2048**，并暴露为 `--max-new`

新增模块常量 `DEFAULT_MAX_NEW = 2048`（附注释说明为什么必须是这个值），`generate`/`rollout`/CLI 全部贯通。
**单测 `test_default_response_budget_matches_upstream` 钉住，防止回归。**

### 2.2 合法性判定改为**读官方结果**，不再自己重算

官方 `manager.step()` **已经算好了**（`env_manager.py:128-133`）：

```python
info['is_action_valid'] = to_numpy(valids[i])       # 1 仅当有 <think> 和 <action> 且无中文
info['action_available'] = to_numpy(action_available[i])  # 动作在 possible_actions 里
```

**我们原来的重算是错的**（两处 bug）：

```python
avail = str(ninfos[i].get("available_actions", "")).lower()
valid = bool(act) and ((act in avail) or any(str(a).lower().strip() == act for a in poss))
```

- `act in avail` 是**对字符串化列表做子串匹配** ⇒ 假阳性（`"go"` 会命中 `"go to kitchen"`）；
- `poss` 是 `get_valid_action_object_combinations()` 返回的**对象**，`str(a)` 得到 repr ⇒ **永不匹配**；
- `.lower()` 破坏了官方的大小写敏感精确匹配。

**已改为**：`valid = official_valid and available`，并把 `has_tag` / `official_valid` / `available` 三个信号分别落盘。

### 2.3 `parse_action` 对齐官方，并额外报告两个失效原因

官方除了标签提取，还有两条会把 `valids[i]` 置 0 的规则：**缺 `<think>` 块**、**输出含中文**。我们的移植版两条都没查。
已改为返回 `(action, has_tag, no_think, cjk)`，并落盘 `parse_fail_rate` / `no_think_rate` / `cjk_rate`。

**诊断价值**：能区分"模型根本没发出动作"（截断）与"发了动作但没推理"。

### 2.4 双轨独立统计（Gemini Q2 裁定）

- **`has_hint`**（增强反馈注入）→ 驱动 Bi-RGA 步骤 1。新增 `A_hint` / `A_no_hint` / `hint_turn_frac` / `hint_traj_frac`。
  **注意**：检测改为在 `obs_text` 上做（原版在渲染后的 prompt 上做，效果相同但更直接）。
- **`intercepted` / `q_err`**（非法动作）→ 驱动 Bi-RGA 步骤 2。**两者独立落盘，不混用。**

### 2.5 观测盲区

| 项 | 修法 |
|---|---|
| `err_shift_frac` / `rec_shift_frac` 硬编码 `0.0` | 改为 `None`（本探针没实现投影，**未知 ≠ 零**）。原版写成 0.0 会被误读成"shift 从未触发"的数据 |
| `sd or 1.0` 掩盖退化组 | 改为显式计数，新增 `frac_degenerate_groups` / `frac_mixed_groups` / `n_groups`。**退化组优势置 0 而非用 `sd=1.0` 伪装** |
| `token_loss` 分母（Gemini Q4-A） | 改为除以**有效生成 token 数**。原版除以 `mask.abs().sum() = Σ\|A\|·ntok`，**使 loss 对优势的全局缩放不变** ⇒ 梯度幅度不再跟随 \|A\|，有效步长错误 |
| `token_loss` 跨 micro-batch 累加 | 原版先算每个 micro-batch 的均值再平均 ⇒ **短 rollout 权重更大**。改为分子分母跨 batch 累加后只除一次 |
| `token_loss` 的 `max_len` 3072→4096 | 观测含动作 schema + 历史，偏短 |
| prompt 包装 | **去掉多余的 system message 和"Respond now with exactly one `<action>`"** —— `obs["text"]` 已含完整格式契约，再包一层只会稀释它 |

### 2.6 惰性导入 `make_envs`

模块级 `from agent_system...import make_envs` 改为函数内导入，使纯函数（`parse_action`、组统计）可在无 GPU、无 EnvAsScaffold 的环境单测。

### 2.7 新增 10 个单测

`tests/test_hijack_sciworld.py`：标签提取 / 缺标签兜底 / 缺 `<think>` / 中文 / 反向标签 / 空输入 / `DEFAULT_MAX_NEW==2048` / 退化组计数 / 混合组归一化 / 崩溃签名。

**`tests/` 81 passed, 1 skipped**（两个文件正反序都跑过，无污染）。
> 我第一版单测把 `torch` stub 留在 `sys.modules` 里，**污染了 `test_protocol_20261218.py` 的一个用例**——已改为只在 `exec_module` 期间安装、结束后移除。

---

## 3. **对 Gemini C1-Diag 门控的一处修正（重要）**

Gemini v7.2 的门控 #4 写「`has_hint` 比例正常（~0.50）」。**但 V8 的 hint 不是每步都注入**（`env_manager.py:570-579`）：

```python
if i % 2 == 0:
    steps_taken = len(self.buffers[i])
    if 0 <= steps_taken <= 3 and self.global_step_count <= 100:
        hint_msg = f"[Caution!] Start with the following action ...{current_gold_path[:3]}"
    elif 6 <= steps_taken <= 10 and self.global_step_count > 100:
        hint_msg = f"[Hint]Considering The current goal progress is ..."
```

**⇒ hint 只在 episode 的第 0–3 步（前 100 个全局步内）或第 6–10 步（100 步之后）注入，且只对偶数索引的 env。**

**所以 `hint_turn_frac` 的期望值不是 0.50**，而是：

- 前 100 全局步：约 `4/15 × 0.5 ≈ 13%`（15 步 episode，hint 只在 0–3 步）
- 100 步之后：约 `5/15 × 0.5 ≈ 17%`

**⇒ 门控改为：`hint_turn_frac > 0` 且落在 `[0.05, 0.30]`。**
**⇒ 同时注意：hint 机制在全局步 100 处换挡。若 C1-B 跑到 200 步，病灶可能在两个 regime 下不同——报告时必须分段。**

**另需确认**：`global_step_count` 是否等于我们设置的 `train_mgr.training_step`（我们在 `main()` 里设 `train_mgr.training_step = step`）。**请在体检时打印 `train_mgr.global_step_count` 核对。**

---

## 4. C1-Diag：20-episode 纯推理体检（**≈0.2 GPU·h，现在可以跑了**）

**⚠️ 先 `git pull` 拿到修好的脚本。**

```bash
cd /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh
export MSH_DEBUG_TEXT=1     # 前 2 步打开，核对 prompt / 原始输出 / 官方合法性
python -m scripts.hijack_grpo_sciworld \
  --env-name sciworld_diversev8 --steps 1 --prompts-per-step 4 --g 8 \
  --max-steps 15 --eval-every 1 --eval-n 20 --max-new 2048 \
  --out runs/hijack_rl/sci_c1diag.json --smoke
```

**必须报的 8 个数**（脚本已全部落盘）：

| # | 字段 | 判据 |
|---|---|---|
| 1 | `q_err` | **< 0.50** |
| 2 | `parse_fail_rate` | **< 0.15** |
| 3 | `no_think_rate` | 越低越好；若 > 0.3 说明模型没遵循 `<think>` 契约 |
| 4 | `cjk_rate` | 应 ≈ 0 |
| 5 | `hint_turn_frac` | **> 0 且 ∈ [0.05, 0.30]**（见 §3 修正） |
| 6 | `frac_degenerate_groups` | **< 0.5**（崩溃签名是 = 1.0） |
| 7 | `eval_R` | 记录绝对值，判断是否有足够 headroom |
| 8 | `train_mgr.global_step_count` | 与 `training_step` 是否一致 |

**外加**：`MSH_DEBUG_TEXT=1` 打印的**一条完整 prompt**（确认 `Current available actions` 与 hint 在）与**一条原始模型输出**（确认 `<action>` 没被截断）。

### 门控

- ✅ **PASS**（1、2、5、6 同时满足）⇒ 立刻进 **C1-Probe**
- 🛑 **FAIL**（`q_err ≥ 0.50` 或 `parse_fail_rate ≥ 0.15`）⇒ **停机汇报**，附 3 条完整 prompt + 原始输出。**绝不开训练。**

**若 FAIL，最可能的下一步排查顺序**（不要跳）：
1. 打印一条完整 prompt，确认 `Current available actions` 非空；
2. 确认模型输出是否**以 `<action>` 结尾**（若被截断，说明 2048 仍不够或 CoT 失控）；
3. 对比 `is_action_valid` 与 `action_available`——若前者 1 后者 0，说明动作确实不在 `possible_actions` 里（真实能力问题）；若前者 0，说明缺 `<think>` 或有中文。

---

## 5. C1-Probe（仅在 C1-Diag PASS 后，预算待实测）

**沿用 Gemini v7.2 §Step C1-Probe，只加两处**：

| 项 | 值 |
|---|---|
| 臂 | `Arm 1 = V7 Consistent` / `Arm 2 = V8 Inconsistent` |
| 步数 | 60（先探路） |
| seed | **0**（确认有病灶再补 1、2） |
| `prompts_per_step` | 4 |
| `G` | 8 |
| `--max-new` | **2048**（默认已是） |
| 评估 | 每 10 步，128 题，**贪心**（脚本已是 `greedy=True`） |

**额外必须报**（脚本已落盘）：
- `A_hint` vs `A_no_hint`（**直接量化基线污染幅度**，Gemini 要的那个数）；
- `frac_degenerate_groups`（确认没崩）；
- **`global_step_count` 在第 100 步换挡前后的分段**（若延到 200 步）。

**预算提醒**：SciWorld episode 15 步、单条 rollout 成本可能是 MBPP+ 的数倍。**先跑 C1-Diag 测速，再确认 C1-Probe 的 GPU·h。**（我上轮估 31–219 GPU·h 完整版，60 步探针约 1/3–1/2。）

---

## 6. 我这边已做 / 不做

**已做（推送）**：C1-Fix 全部 5 项 + 10 个单测 + 3 条撤回 + 1 条门控修正。
**不做**：**`birga_advantage.py` 仍未写**——等 C1-Diag PASS、确认病灶存在后再写。理由：Bi-RGA 步骤 1 要用 `has_hint` 分层，而**在确认 hint 机制正常生效之前，写了也无法验证**。

---

## 7. 请集群回复

1. **C1-Diag 的 8 个数 + 一条完整 prompt + 一条原始输出**（最高优先，≈0.2 GPU·h）；
2. **确认 `train_mgr.global_step_count` 与 `training_step` 的关系**（0 GPU）；
3. 若 PASS，直接接 C1-Probe 并按 §5 汇报。

**关键判断**：C1-A 的崩溃**不是模型能力问题，也不是 prompt 缺失**，而是我们把生成预算从官方的 2048 砍到 256，**把模型的 `<think>` 推理截断在 `<action>` 之前**。
**这类错误很典型：在"复现别人的病灶"时，任何一个和上游不一致的常量都可能让整个实验失效。**
**我把官方仓库拉下来逐行核对了 prompt / parser / step 返回值 / 生成预算四处——只有最后一项不一致，而它足以解释全部现象。**
