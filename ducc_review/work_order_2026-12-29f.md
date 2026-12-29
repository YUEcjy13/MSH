# 2026-12-29f（C1-Diag2 FAIL）：**贪心是我引入的退化条件**；vLLM 是硬前提；又发现两处上游差异（KL loss 缺失）

> 基线 `a72c35b`。**本轮推送：`hijack_grpo_sciworld.py`（评估解码改为上游的 `temperature=0.4 + do_sample`，不再硬编码贪心）。83 passed。**
> 集群本轮做得很好——**按我上轮要求"以代码为基准核对"，抓出了我三处错误**。本工作单先认账，再给下一步。

---

## 0. 我认账的三处（集群抓出）

| 我写的 | `scripts/run_sciworld.sh` 实际 | 处置 |
|---|---|---|
| 「官方 `max_response_length=2048`」 | **`data.max_response_length=1024`**（第 34 行）。2048 是 `train.sh` 的值，**不是 SciWorld 脚本的值** | **撤回。** 1024 与 2048 哪个是论文实际设定**仍未确定**，见 §2 |
| 「评估用贪心」（我在 2026-12-29c 工作单里建议的） | **`val_kwargs.temperature=0.4, val_kwargs.do_sample=True`**（第 57–58 行） | **撤回。这是我引入的退化条件**——见 §1 |
| 「`max_thinking_budget=800`」 | **整段被注释掉**（`vllm_rollout_spmd.py:327-354`），**死代码** | 撤回。**上游没有任何思考预算限制** |

**我上轮说"论文正文已经不可靠，代码才是基准"——集群照做了，结果先抓出的是我自己的错。这条要求是对的。**

---

## 1. 【最重要】贪心解码是退化的，评估指标恒为 0 与模型能力无关

集群的闭合探测（同一份已落盘 prompt）：

| 预算 | 贪心 | 采样（T=1.0 / top_p 1.0 / top_k 50） |
|---:|---|---|
| 1024 | ❌ 不闭合 | — |
| 2048 | ❌ 不闭合 | ❌ |
| 4096 | ❌ **仍不闭合（确定性打转）** | ✅ **闭合**：`</think>` ~5979 字符、`<action>` ~6649 字符 |

**⇒ 贪心解码下模型沿同一条推理无限打转（"Wait, …" / "Alternatively, …"），预算再大也不收敛。**
**⇒ 我们的 eval 硬编码 `greedy=True` ⇒ `eval_parse_fail_rate` 恒为 1.0，**这是我们自己制造的失效**，不是模型问题。**

**我已在代码里改掉**：新增 `--eval-greedy`（默认关）、`--eval-temperature`（默认 **0.4**，对齐上游）、`--eval-top-p`、`--eval-top-k`。

**⚠️ 训练 rollout 的 temperature 保持 1.0**（verl 默认 `ppo_trainer.yaml:107`）——**不要动**。

---

## 2. 1024 vs 4096 的矛盾：必须先测 CoT 长度分布

**矛盾**：`run_sciworld.sh` 用 **1024**，FEEs 报初始 **23.58%**；但我们的探测显示**这一条 prompt** 在 4096 采样下才闭合（`</action>` ~6649 字符 ≈ 1700–2000 token）——**1024 根本装不下**。

**⇒ 两种可能，必须区分：**

| 可能 | 含义 |
|---|---|
| **A.** 我们探测用的那**一条 prompt**（种子形状遗传学任务）恰好是难任务，CoT 特别长 | **1024 对多数任务够用**，我们被 n=1 误导 |
| **B.** 1024 确实装不下，FEEs 的 23.58% 来自别的配置（如 `train.sh` 的 2048） | **需要更大预算** |

**⇒ 决定性实验（便宜）：在 30–50 条不同任务上测 CoT 长度分布。**
**必须报**：闭合率 @1024 / @2048 / @4096（采样 T=1.0）、CoT 长度分位数、按任务难度分层。

**⚠️ 不要用 n=1 的探测结果定预算。** 这正是"小样本波动导致误判"的典型。

---

## 3. 【新发现】我们的移植版缺 KL loss

集群没报这条，我核对 `run_sciworld.sh` 时发现：

```
actor_rollout_ref.actor.use_kl_loss=True \
actor_rollout_ref.actor.kl_loss_coef=0.01 \
actor_rollout_ref.actor.kl_loss_type=low_var_kl \
algorithm.use_kl_in_reward=False
```

**⇒ 上游 SciWorld 用 KL 正则（系数 0.01，low_var_kl）。我们的移植版完全没有 KL。**

**影响**：M1（MBPP+）我们用 `kl_coef=0.0`，这是**当时的设定**；但**SciWorld 上游是 0.01**。缺 KL 会让策略漂移更快，**可能放大或掩盖震荡病灶**。

**⇒ 这是 C1-Probe 的前置项，不是诊断的前置项。** 需要一个冻结的参考模型（`use_kl_loss=True` 需要 ref policy），实现成本中等。

**决策点**：C1-Probe 之前必须决定——**(a) 实现 KL loss 对齐上游**，还是 **(b) 不用 KL 并在报告里写明偏差**。
**我倾向 (a)**，因为病灶本身就是"训练不稳定"，缺 KL 会让"是否稳定"这个判断失去参照。

---

## 4. 吞吐：vLLM 是硬前提，不是优化项

集群实测（1×H100，HF generate，2048 token，8 条一批）：

| 阶段 | 实测/推算 |
|---|---|
| 32 条 × 2048 token | **5.5–6.5 min/轮**（≈200–220 tok/s） |
| 15 轮训练 rollout | **90–100 min** |
| eval 20 条 | **≈56 min** |
| **C1-Diag 单步合计** | **≈150 min > 2.5 h 时限** |
| **C1-Probe 60 步 + 每 5 步评估** | **≈100 GPU·h** |

**⇒ 我上轮给的 A/B 路线问题，实测答案是：HF generate 不是"慢一点"，是根本跑不完。**

**⇒ 采纳集群建议：先做 vLLM rollout-only 诊断（不训练、不写 advantage），测同一批 prompt 的吞吐与闭合率，拿到数再定 C1-Probe 规模。**

**同时提醒**：`stop="</action>"` 这个省 60% 预算的办法，**在训练时不能直接用**——我们的 `token_loss` 会在 completion 末尾追加 `eos_token_id`，若在 `</action>` 处停止，等于训练模型"发出 `</action>` 后立刻 EOS"，而上游训的是自然续写。**探针阶段可用，训练阶段是偏差，必须写明。**

---

## 5. 下一步执行顺序（严格门控）

### Step 1（0 GPU，已完成）✅
评估解码改为 `temperature=0.4 + do_sample`（对齐上游），不再硬编码贪心。

### Step 2（**最高优先，~0.5–1 GPU·h**）：**vLLM rollout-only 双诊断**

**不训练、不写 advantage、不算 loss。** 一次拿到三件事：

| # | 测什么 | 判据 |
|---|---|---|
| **2a** | **CoT 长度分布**（30–50 条不同任务，采样 T=1.0）：闭合率 @1024/@2048/@4096、长度分位数 | 解决 §2 的矛盾，定预算 |
| **2b** | **vLLM 吞吐**：条/秒、峰值显存 | 决定 C1-Probe 规模 |
| **2c** | **C1-Diag 的 8 个数**（用 §2a 定下的预算跑 20 episode） | 见下 |

**C1-Diag 门控**（沿用，只把 `q_err` 换成 `env_rejected_rate`）：

- ✅ **PASS**：`parse_fail_rate < 0.15` **且** `env_rejected_rate < 0.50` **且** `hint_turn_frac ∈ [0.05, 0.30]` **且** `frac_degenerate_groups < 0.5`
- 🛑 **FAIL** ⇒ 停机汇报，附 3 条完整 prompt + 3 条完整原始输出

### Step 3：KL loss 决策（§3）
在 Step 2 跑的同时决定 (a) 实现 KL 还是 (b) 写明偏差。

### Step 4：C1-Probe（Step 2 PASS 后）
配置见 §6。

---

## 6. C1-Probe 配置（对齐 `run_sciworld.sh`，偏离项写明）

| 项 | 值 | 来源 |
|---|---|---|
| 模型 | `Qwen3-4B-Thinking-2507` | 论文 §Implementation |
| lr | **1e-6** | `run_sciworld.sh:40` |
| KL | **use_kl_loss=True, coef 0.01, low_var_kl** | `run_sciworld.sh:44-46`（**我们目前缺**） |
| 训练采样 | **T=1.0 / top_p 1.0 / top_k 50** | verl 默认 |
| **评估采样** | **T=0.4 / do_sample=True** | `run_sciworld.sh:57-58`（**已改**） |
| `test_freq` | **5** | `run_sciworld.sh:78` |
| `train_batch_size` | 16（**我们可能降到 4**，写明偏差） | `run_sciworld.sh` `TRAIN_SIZE=16` |
| `G` | 8 | `GROUP_SIZE=8` ✓ |
| `history_length` | 2 | ✓ 一致 |
| `max_prompt_length` | **6000**（我们 6144，偏大更安全，保留） | `run_sciworld.sh:33` |
| `max_response_length` | **由 §2a 决定** | `run_sciworld.sh:34` 是 1024 |
| 步数 | 60（探路） | 论文是 200 |

**病灶门控（沿用 Gemini v7.2）**：
- **(a) 震荡** $\sigma_\Delta(\text{Arm2})/\sigma_\Delta(\text{Arm1}) \ge 1.5$ 且 seed 同向
- **(b) 信用** `A_err > +0.10` 或 `A_rec < −0.15`，触发步数占比 ≥30%
- **(c) 性能** 平均差 ≤ −3.0pp 且 ≥70% 评估点同向

---

## 7. 我已做 / 不做

**已做并推送**：评估解码改对齐上游（`--eval-greedy` 默认关、`--eval-temperature=0.4`）。83 passed。
**不做**：`birga_advantage.py` 仍不写——等 C1-Diag PASS、确认 `has_hint` 机制正常生效后再写。

---

## 8. 请集群回复

1. **Step 2 的三件事**（2a CoT 长度分布 / 2b vLLM 吞吐 / 2c C1-Diag 八个数）——**最高优先**；
2. **§3 的 KL loss 决策**：(a) 实现还是 (b) 写明偏差；
3. 若 2a 显示 1024 够用 ⇒ 用 1024（零偏差）；若不够 ⇒ 用 2a 定出的预算，**写明这是与上游的唯一偏差**。

**关键判断**：本轮我们连续抓出**五处与上游不一致**——`max_new`（256）、模型（Instruct→Thinking→**Thinking-2507**）、合法性判据（我改错的相与）、**评估解码（我建议的贪心）**、**KL loss（我们缺）**。

**这五处没有一处会报错，全部只会给出一个看起来"合理"的 null。**

**我上轮说"以代码为基准"，集群照做后先抓出的是我自己的两处错。这说明这条要求应该双向执行——我给的工作单里的每一个常量，也都要对照 `scripts/run_sciworld.sh` 核一遍，而不是从论文正文抄。**
