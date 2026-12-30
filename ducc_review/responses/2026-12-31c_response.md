# 2026-12-31c：Step 1 完成——**组级投影在 err 侧 0/16 触发**，轨迹级把 20 个错误轮全部归零；Step 2 冒烟进行中

按 `work_order_2026-12-31c.md` 执行。**Step 1（0 GPU）已完成；Step 2 的冒烟作业已提交（2133309），排队中。**

---

## 1. Step 1（P0-A）：组级 vs 轨迹级，五项指标

数据：`bfcl_diag_base_128_thinking.json` 的 128 条 base episodes（16 组），工具 `scripts/birga_projection_compare.py`（0 GPU）。

| 指标 | **组级（现行）** | **轨迹级（建议）** |
|---|---:|---:|
| ① err 侧触发（组占比） | **0.000（0/16）** | **0.3125（5/16 组；10 条轨迹）** |
| ① 覆盖的成功轨迹 | **0/10** | **10/10** |
| ② rec 侧触发（组占比） | 0.250（4/16） | 0.3125（5/16 组；24 条轨迹） |
| ② 覆盖的失败轨迹（74 条含 rec 轮） | 只在 4/16 组内被改动 | 24 条 rec 轮轨迹直接归零 |
| ③ 投影后 `A_err｜R=1` | **+1.486（未变）** | **0.000** |
| ③ 投影后 `A_rec｜R=0` | −0.157 | 0.000 |
| ④ `pathology_prevalence` | 0.3125 | 0.3125 |
| ⑤ 移除的梯度质量占比 | **1.36%** | **12.54%** |

投影前：`A_err｜R=1 = +1.486`（20 个错误轮，分布在 10 条成功轨迹上）、`A_rec｜R=0 = −0.204`（132 个恢复轮）。

**⇒ 组级盲区被证实，且是结构性的**：

- 一组 8 条里只要失败占多数，组内 err 均值就是负的 ⇒ **组级投影一次都不触发** ⇒ 那条成功轨迹的错误轮**完整保留 +1.49**；
- 轨迹级按 `err := min(Ã_i, 0)` 把这 20 个错误轮**全部归零**，不引入任何超参、不改组内奖励差。

**⇒ `Scale-Matched` 对照臂的缩放系数**：
- 轨迹级：`×(1 − 0.1254) = 0.875`
- 组级：`×(1 − 0.0136) = 0.986`

（两项都已写进 `birga_projection_compare.json`，可直接用于第五臂。）

## 2. `kl_coef` 确认：**0.0**

`hijack_grpo_mbpp.py` 里没有参考策略、没有 KL 项（`grep ref_log|disable_adapter` 为空），即 M1 的四臂严格处于 `kl_coef = 0.0`。**Plan C1 沿用 0.0**，以保持跨环境可比。

## 3. Step 2（Plan C1）冒烟：已提交，两道硬门待判

**装置**（`scripts/math_probe.py`）直接复用 TACA 的部件，不重写：

| 部件 | 来源 |
|---|---|
| prompt | `prompts/informal_math_training.py`（turn 0 用 `NO_HIS`，其后 `WITH_HIS` + `[Action k: …, Observation k: …]` 记忆行） |
| 解析 | `projection.parse_math_action` |
| 沙箱 | `tools.manager.InformalMathToolGroup.python_code`（subprocess，30 s 超时） |
| 奖励 | `utils.qwen_math.compute_score` |

**一处被迫的偏差**：`utils.math_verify` 依赖 HuggingFace 的 `math_verify` 包，集群离线、PyPI 不可达 ⇒ 改用 TACA 自带的规则版回退 `qwen_math.compute_score`，结果里记 `verifier="qwen_math"`。

**数据**：`dataset/math_lighteval/{train}.parquet`（镜像 `SevenAIGmbH/MATH-lighteval` 重定向后取得，7500 行；Level 3–5 共 **5586** 题；答案从 `\boxed{}` 解析）。
（test 分片在镜像上**两次下载都被截断**（footer 缺失），暂不影响本步；若后续要评测集，需要换源。）

**冒烟配置**：4 条 × 2 个预算（2048 / 4096），`max_steps=8`，Level 3–5。
**判据**：`tool_call_traj_frac ≥ 0.50`、`parse_fail_rate < 0.05`。

*（结果与判定待作业完成后补入。）*

## 4. 产物

- `scripts/birga_projection_compare.py`、`runs/hijack_rl/birga_projection_compare.json`
- `scripts/math_probe.py`、`scripts/b2_math_smoke.slurm`
- `dataset/math_lighteval/train.parquet`（2.99 MB）
- 实验记录：E105
