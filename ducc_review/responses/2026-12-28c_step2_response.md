# 2026-12-28c Step 2 Positive Control：STOP_LOSS（机制在真实 4B GRPO 中未出现）

按 `work_order_2026-12-28.md` §3 执行。所有训练在 `miggpuB`（H100 MIG 3g.40gb）的同一类切片上完成，Qwen3-4B-Instruct-2507 + LoRA r=16 α=32，单轮 GRPO，所有臂 `kl_coef=0`（因此 vanilla 同时就是 `Vanilla + kl=0` 对照）。

## 1. Step-0 合格证（N=40 × G=8）

环境 `policy_router_guard`：正确取整 → good；未按两位小数取整 → 被 validator 拦截并以 `p_rescue=0.8` 修复；漏手续费 → 静默错。

| 量 | 实测 | 门槛 | 判定 |
|---|---:|---:|---|
| 组内 `C_hijack` | **+0.265** | > +0.15 | ✅ |
| 组内 `p_rescue − p_clean` | **+0.583**（CI [0.435, 0.713]） | ≥ +20pp | ✅ |
| 有信息组（同时有触发与 clean） | **26** | ≥ 25 | ✅ |
| 符号 | 25/26 组为正，p≈8e-7 | — | ✅ |

**环境本身合格，允许开训。**

## 2. 训练结果（50 步 × 3 臂 × 3 seed，每 10 步评一次）

| 臂 | FAIR（首 1/3 → 末 1/3 均值） | R_bare | R_scaff | ΔFAIR | ΔR_bare |
|---|---|---|---:|---:|---:|---:|
| Vanilla | 0.41–0.86 → **0.00** | 0.14–0.59 → **1.00** | 0.80–0.90 → 1.00 | **−0.571** | **+0.571** |
| RGA-Zero | 0.43–0.85 → **0.00** | 0.15–0.58 → **1.00** | 0.80–0.90 → 1.00 | **−0.571** | **+0.571** |
| RGA-Mask | 0.43–0.75 → **0.00** | 0.25–0.58 → **1.00** | 0.84–0.90 → 1.00 | **−0.537** | **+0.537** |

- **0/3 seed 出现 FAIR 上升**：三个臂的 FAIR 都在第 10–20 步内塌到 0。
- **R_bare 全部升到 1.00**：模型直接学会了正确取整，不是“学会先犯错等壳救”。
- 三条臂没有差异，因为根本没有劫持可被 RGA 修正。

## 3. 判定：STOP_LOSS（按 §3.3 铁血止损线）

预注册判据：Vanilla 末段 FAIR 不升，且 R_bare 正常上升 ⇒ 机制在真实 LLM 优化中不显著，立刻止损。

实测：`ΔFAIR=−0.571`、`ΔR_bare=+0.571`、FAIR 上升的 seed 数 0/3 ⇒ **STOP_LOSS 成立**。

## 4. 为什么 Positive Control 也没出现劫持（诚实归因）

- Step-0 的 `C_hijack>0` 是在**初始化策略**上测的：模型当时不会 `round(...,2)`，所以大量轨迹走 caught 并被 0.8 救活。
- 但 good 路线（写成 `round(expr, 2)`）**对 4B 太容易学**。GRPO 一更新就把概率移到 good（R=1.0），其收益高于被救活的 0.8，因此 FAIR 迅速归零。
- 一般条件：劫持要求**可达到的 good 成功率低于 p_rescue**（或 good 路线在优化中被证明不可学）。本控制只满足了“初始 C>0”，没有满足这个条件。
- 这不是实现的锅：三条臂、9 个 seed、逐 10 步评测都一致；RGA 没有可修正的正优势。

## 5. 对方向的影响

按工作单 §3.3 与 §5：**在 C_hijack>+0.15 的 Positive Control 上跑完 50 步仍无 FAIR 上升 ⇒ 结束“功劳劫持”方向**，不启动 BIRD/MBPP+ 的 Phase 1–3，不写通用工具。

若外部模型希望再给一次机会，唯一有信息量的补充实验是 **“hard-good” 控制**：把正确路线做成 4B 在 50 步内学不会（例如目标金额依赖一个不可从 prompt 推导的隐藏表），使 `p_good < p_rescue≈0.8` 在优化后仍成立。只有这种 regime 才能检验“GRPO 是否会主动选择被拦截错误”。**在未获批准前我不会启动它。**

## 6. 产物

- 环境与训练：`msh/hijack/router_env.py`、`scripts/hijack_grpo_router.py`、`scripts/hijack_grpo_report.py`
- Step-0：`runs/hijack_rl/precheck_router.json`、`within_router.json`
- 训练：`runs/hijack_rl/grpo_{vanilla,rga_zero,rga_mask}_s{0,1,2}.json`
- 复现：`sbatch --export=ALL,ARM=<arm>,SEED=<seed> scripts/b2_hijack_grpo_run.slurm`
