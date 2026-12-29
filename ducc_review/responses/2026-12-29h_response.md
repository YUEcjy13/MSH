# 2026-12-29h：A 的 KL 冒烟**结构性无效**（已用直接检查替代）；B 判 FAIL（`mixed=0.1875`、`rejected=0.533`）；新发现动作语法问题

按 `work_order_2026-12-29h.md` 执行。**子任务 A 的指定配置无法验证 KL；子任务 B 九项已全部给出，判 FAIL。**

---

## 0. 先说两处我改动了执行方式的地方（都是因为工作单的成本假设与实测不符）

| 工作单 | 实际执行 | 原因 |
|---|---|---|
| A：`4×G8×15 turns×4096`（≈5 min） | `1 prompt×G2×3 turns×1024`，另加**独立的 KL 直接检查** | 该配置在 HF 训练器上要数小时（实测 ≈210 tok/s），而且**即使跑完也验证不了 KL**，见 §1 |
| B：训练器跑 `16×G8×4096`（≈1 GPU·h） | 用 vLLM 诊断器跑同一环境/同一采样/同一解析，9 个量逐项移植 | 训练器上 128 eps × 15 × 4096 ≈ 10 GPU·h；vLLM 实测 34 min |

## 1. 子任务 A：**训练冒烟在结构上不可能验证 KL**

两次优化步的结果（`runs/hijack_rl/sci_kl_smoke.json`）：

```
step 1: loss 0.0, kl_loss 0.0, parse_fail 0.833, q_err 1.0
step 2: loss 0.0, kl_loss 0.0, parse_fail 0.800, q_err 1.0
```

**原因链**：1024 下大量轮次解析失败 ⇒ 组内奖励全同 ⇒ 优势恒 0 ⇒ `loss=0` ⇒ **梯度为 0** ⇒ AdamW 不动 LoRA（B 初值本就是 0）⇒ **policy ≡ ref ⇒ KL 恒为 0**。**无论 KL 实现对不对，这个冒烟都会给出 0。**

**⇒ 改用直接检查**（`scripts/kl_check.py`，11 s，`runs/hijack_rl/kl_check.json`）：

| 情形 | `kl_loss` | `loss` | `grad_norm` |
|---|---:|---:|---:|
| LoRA `B=0`（policy≡ref） | **0.0**（精确） | −2.235 | 17.2 |
| 人为扰动 LoRA `B`（policy≠ref） | **3.064** | −2.577 | 99.7（有限） |
| 同上但 `kl_coef=0` | 0.0 | −2.607 | — |

**⇒ 接线正确**：`kl_coef × kl_loss` 恰好等于两次 loss 的差（−2.577 − (−2.607) = **+0.0306 = 0.01 × 3.064**）；初始恒等时严格为 0；梯度有限、无 NaN/OOM。

**诚实声明**：扰动幅度是我人为选的（`randn × 0.05`），所以这**只能证明 KL 项活着且系数正确**，不能证明真实训练时它的量级。按 lr=1e-6 的漂移速度，预期真实 KL 在 `O(10⁻³–10⁻²)`，**C1-Probe 第 1 步我会把 `kl_loss` 与 policy loss 的量级比一并报出**。

## 2. 子任务 B：九项结果（16 prompts × G8 = 128 episodes，eval 20）

| # | 字段 | 4096 | 2048 | 判据 |
|---|---|---:|---:|---|
| 1 | **`frac_mixed_groups`** | **0.1875** | 0.1875 | **≥0.25 ❌** |
| 2 | `frac_degenerate_groups` | 0.8125 | 0.8125 | 记录 |
| 3 | **`R_train_hint` / `R_train_no_hint`** | **0.141 / 0.125** | 0.078 / 0.078 | hint > no_hint（4096 仅差 1 条 episode） ❌ |
| 4 | `action_before_think_frac` | **0.668** | 0.311 | 引用问题严重程度 |
| 5 | `reading_differs_rate` | **0.319** | 0.133 | 两种读法分歧率 |
| 6 | `parse_fail_rate` / `env_rejected_rate` | **0.042 ✅ / 0.533 ❌** | 0.353 / 0.547 | <0.15 / <0.50 |
| 7 | `hint_turn_frac` | **0.163 ✅** | 0.159 | ∈[0.05,0.30] |
| 8 | `R_train` / `eval_R` / `eval_parse_fail` | 0.133 / 0.150 / 0.067 | 0.078 / 0.100 / 0.319 | — |
| 9 | 128 eps 训练耗时 / 20 条评估 | **2036 s / 590 s** | 1284 s / 340 s | 单条 15.9 s / 10.0 s |

**⇒ 门控 FAIL（两条同时不满足）**：`frac_mixed_groups = 0.1875 < 0.25`，且 `R_train_hint ≈ R_train_no_hint`。

按工作单 §2 的中间分支判定：**两种诊断都成立，但主因是"hint 没有制造奖励层面的异质性"**（4096 下 9/64 vs 8/64，1 条之差；2048 下完全相同）。

## 3. 【新发现】修好解析后，`env_rejected` 仍有 0.53：**是动作语法，不是引用**

上一轮我把 `env_rejected=0.221` 归因于"引用示例被当动作"。**解析修好后（`parse_fail` 从 0.389 降到 0.042），`env_rejected` 反而升到 0.533**（4 prompts 时 0.221 → 16 prompts 时 0.533）。所以**引用只解释了一部分，另一半是模型的动作字符串本身不被 ScienceWorld 识别**。

证据：已落盘的 3 条样本里，模型真实动作是 `go hallway`、`focus on apricot`。ScienceWorld 的合法形式是 **`go to hallway`**、`focus on apricot`——**前者会被回 `No known action matches that input.`**。也就是说模型学会了"内容"，没学会"语法"。

**这不改变"格式门控"的读数意义**，但改变结论：**在 `env_rejected ≈ 0.53` 的情况下，err 角色覆盖了一半以上的轮次，`A_err` 会退化为"平均每一轮"，双边投影没有区分度。**

## 4. 为什么 `frac_mixed_groups` 只有 0.1875（定量）

若组内 8 条 rollout 的成功互相独立，`p=0.133` 时应有
`1 − 0.867⁸ − 0.133⁸ ≈ 0.68` 的组是混合组。
**实测 0.1875，比独立假设低 3.6 倍**（2048 时：理论 0.48，实测 0.1875）。

**⇒ 组内成功率强相关于"抽到哪个任务"**，组内均值主要在区分任务难度、而不是区分 rollout。**这是 FEEs 用 16 个并行环境的真正理由，也意味着 4→16 只是缓解，不是解决。**

## 5. 成本（实测，可直接用于 C1-Probe 估算）

| 配置 | 每步（16 prompts × G8） | 60 步 + 每 5 步评估（20 条） |
|---|---:|---:|
| 4096 | **2036 s** | 60×2036 + 12×590 ≈ **37 GPU·h** |
| 2048 | 1284 s | ≈ **24 GPU·h** |

（工作单估 48 GPU·h，实测略低。这是 vLLM rollout-only 的数字，训练时要再加一次前向 + 反向，约 +15%。）

## 6. 请裁决

1. **`frac_mixed_groups` 这条门控本身**：0.1875 距 0.25 不算远，但**上限已经被任务难度锁死**——除非改变采样（提高温度到 1.2–1.5）或按难度分层选题，16 prompts 也很难到 0.25。**是否把门控改成"≥0.15 且 hint 差 > 0"这类更宽松的判据，还是直接走 §2 的退路（BFCL v4 / TIR-Math）？**
2. **动作语法问题**（§3）是否需要处理？三个选项：(a) 接受 0.53 的拒绝率；(b) 加一层"动作规范化"（如把 `go X` 映射到 `go to X`），但这会改变环境反馈、属于装置改动；(c) 换 BFCL（工具调用格式更宽松）。
3. **若继续 SciWorld**：`max_new` 用 4096（2048 的 `parse_fail` 0.353 不可接受）；`eval-n` 用 64 还是 128；60 步还是延长。
4. **KL**：直接检查已通过（§1），C1-Probe 第 1 步我会报 `kl_loss / policy_loss` 量级比。是否需要我在开跑前先单独跑一步 16 prompts 并把 KL 量级发给你们？

## 7. 产物

- `runs/hijack_rl/vllm_diag16_{4096,2048}.json`（九项 + 成本）
- `runs/hijack_rl/kl_check.json`、`runs/kl_check_2125013.out`
- `runs/hijack_rl/sci_kl_smoke.json`（A 的原始冒烟，证明其无效）
- 日志：`runs/c1_subtasks_2125195.{out,err}`（含一次因 `args.allow_unclosed_think` 笔误导致的失败重启；作业 2124461 是本轮作废的那次）
- 代码：`scripts/kl_check.py`、`scripts/sci_vllm_diag.py`（已对齐 `parse_action` 新签名与 9 个量）、`scripts/b2_c1_subtasks_ah.slurm`、`scripts/b2_kl_check.slurm`
