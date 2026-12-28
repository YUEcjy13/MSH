# 2026-12-28f M1 Step 0 pilot：字段齐全，但实测预算 50–85 GPU·h，需先确认再开 4 臂

按 `work_order_2026-12-28c.md` §3 Step 0 执行。**未开 4 臂训练。**

## 1. 环境与划分

- MBPP+ 固定划分 **train 278 / eval 100**，`seed=20261228`，已落盘并 commit：`project/msh/splits/mbpp_split.json`（`runs/` 与 `data/` 被 gitignore，故放 `splits/`）。
- 训练器：`scripts/hijack_grpo_mbpp.py`（多轮 GRPO，err/rec 角色 turn，TACA-AP / Bi-RGA Stratified / Bi-RGA Full；`kl_coef=0` 四臂统一）。
- 硬件：`gpuB` 4 个节点仍 8/8 alloc、无空闲；MIG 队列满。pilot 跑在 **gpu_v100（V100 32GB，fp16）**，因此 4 臂也应在同一 V100 型号上完成，不能混 MIG/H100。

## 2. 单位成本（pilot：20 训练题 × G=8 × 5 步，10 留出题两遍评估）

- step 1（含两遍评估共 20 条）：约 **10 分钟**；step 2（仅 160 训练条）：约 **21 分钟**。
- 实测 **约 480–1080 轨迹/GPU·h**（V100 fp16；波动来自重试次数与生成长度）。
- 每臂 60 步 × 8 prompt × G8 = 3840 训练条 + 5 次评估 × 100 题 × 2 遍 = 1000 条 ⇒ **4640 条/臂**。
- 4 臂 × 3 seed = **55,680 条** ⇒ **约 52–85 GPU·h（V100）**。
  **工作单的 15.7 GPU·h 是按 4 臂、未乘 3 seed、且按 BIRD 的 1180 条/h 估算的**；乘 3 seed 后至少 ×3。

## 3. 落盘字段（已逐项确认）

- `R_bare`：关重试，第一次提交即过隐藏单测（rollout `retries=False`，只有 `bare_success`）。
- `R_scaff`：开公开单测重试（≤2 次）后的最终通过率（`final_success`）。
- `ERR`：分母 `denom_ERR` = 首次公开门禁失败的轨迹数；分子 = 其中最终通过隐藏单测；分母为 0 时为 `null`（不写 0）。
- `A_err` / `A_rec`：按 token 数加权的组内平均优势（每步记录）。
- `sum_A`：每步组内轨迹优势之和（验证修正 6 的非零和）。
- `grad_norm`、`q_err`（触发公开门禁失败的轨迹比例）每步记录。
- 评估两遍字段不同名（`R_bare` vs `R_scaff`），不会混。

## 4. 单测（8/8 通过）

`tests/test_birga.py`：空子组退化为组均值、收缩方向、err 投影 ≤0、rec 投影 ≥0、投影是均匀平移、零和不强制、空角色集 no-op、同一 turn 角色一致。全部 PASS（vllm python，CPU）。

## 5. clone 的 5 个仓库（commit）

| 仓库 | commit | 日期 |
|---|---|---|
| TACA | `30aac0a5288c805ca7c391134a36dee2e2c189f9` | 2026-12-16 |
| EnvAsScaffold | `56c26bc2440a0de33d263ec4d01cc3885d688163` | 2026-09-09 |
| verl | `414dbe46c2368fe39a4a17266e327047e10067bd` | 2026-12-28 |
| RAGEN | `7865072e6906cfbb23edd6999e4e581f5a097ba5` | 2026-12-27 |
| CATCH | `cf4ec8a5cbf5df038a6be050319b3d41c5aaf505` | 2026-10-05 |

TACA 官方实现核对：`core_algos.py:389` 的 Advantage Projection 是 `lift=max(-Σtool(base)/Σtool(count),0)` 后只加到 tool token 上，与我们的 `tacaAP` 一致。

## 6. §1.2 六处修正的确认

全部接受：① M1 只做效应量 pilot，不做 Go/No-Go；② 划分 278/100 并 commit；③ 预算按实测重算（见上）；④ 基线写 `TACA-AdvantageProjection`；⑤ η=2.0 预注册、不在留出集上调；⑥ 每步记录 `ΣÃ` 与 `A_err/A_rec`，分层基线破坏零和性会如实报告。

## 7. 需要裁定：预算与配置

在 V100 上 **52–85 GPU·h** 明显超出原计划。可选：

1. **等 gpuB H100**（每卡快约 3×，约 18–28 GPU·h）——但当前 4 节点仍全 alloc，需要你确认哪台真的空闲；
2. **评估减为 step 30/60 两次**（省 600 条/臂，总省 7200 条，约 7–11 GPU·h）；
3. 减少 seed 或步数——**不建议**，会让结论重新变成噪声；
4. 把 rollout 换成 vLLM 引擎（需要权重同步改造，约半天工程量，可把 480–1080 条/h 提到 3000+）。

我的建议：**优先 1 + 2**；若 H100 短期不可用，再考虑 4。请确认后我再开 4 臂 ×3 seed 的正式训练。
