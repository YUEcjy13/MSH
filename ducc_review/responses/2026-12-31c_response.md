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

### 3.1 冒烟结果：**两道硬门都没过**

| 预算 | `tool_call_traj_frac` | `parse_fail_rate` | 工具调用总次数 | `exec_error_rate` | 平均轮数 | 单条耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 2048 | **0.25** ❌ | **0.833** ❌ | 2 | 0.50 | 1.5 | 6.9 s |
| 4096 | **0.25** ❌ | **0.667** ❌ | 2 | 0.50 | 1.5 | 9.8 s |

**逐条**（4096）：4 条里 **3 条在第一轮就结束、一次工具都没调**；只有 1 条（Level 5）调了 2 次、其中 1 次执行报错，且它最终答对（`R=1`）。

**⇒ 与 TIR.pdf Table 1 的警告完全一致**：Qwen3-4B-Thinking 在这类设定上**几乎不调用工具**（TIR 报 0.07 次/题）。`tool_call_traj_frac = 0.25 < 0.30` ⇒ **按工作单判据属于"模型不调工具"，不得硬训**。

**下一步按工作单 §3 的门控**：核对 TACA 官方 prompt 与底座（TACA 用 `Qwen2.5-Math/1.5B/3B`），必要时换模型重测。

### 3.2 原始输出（`math_dump_4096.json`）：**不是截断，是不遵守标签协议**

| dump | 长度 | `<think>` 闭合 | `<python_code>` | `<answer>` | 判定 |
|---|---:|---|---|---|---|
| 0 | 10,572 字符 | ❌ | ❌ | 有（但 think 未闭合） | 跑题 |
| 1 | 12,142 字符 | ✅ | ❌ | ❌ | 写成纯 markdown 推导 |
| 2 | 2,918 字符 | ✅ | ✅ | ✅（**同一步两个动作，违反协议**） | 协议违反 |

**⇒ 与 TIR.pdf Table 1 的 0.07 次/题一致：这个模型不愿意把工具调用当作动作**，不是预算问题（`max_new` 2048→4096 只把 `parse_fail` 从 0.83 降到 0.67）。

### 3.3 换底座的尝试（工作单授权的 0.3 GPU·h 分支）

- TACA README 的参考底座是 **`Qwen/Qwen2.5-1.5B-Instruct`**（不是 Math 系列，我们上轮的表述需要修正）。
- **该 checkpoint 的权重在 Xet 存储上（`cas-bridge.xethub.hf.co`），本集群解析不了这个域名**；`HF_HUB_DISABLE_XET=1` 也不生效（服务端仍重定向到 xet-bridge）。小文件（config/tokenizer）能下，`model.safetensors` 不能。
- 退而求其次：共享盘 `/seu_nvme/ogai/models/Qwen2.5-7B-Instruct`（**同家族、同 chat 格式**，4 个 shard 齐全）。

### 3.4 Qwen2.5-7B-Instruct 的冒烟：**同样不遵守单步单动作协议**

| 量 | 值 |
|---|---:|
| `tool_call_traj_frac` | **0.0** |
| `parse_fail_rate` | **1.0** |
| `R` | 0.25 |
| 平均轮数 | 1.0 |
| 单条耗时 | 7.7 s |

**原始输出显示原因与 4B 不同**：7B 在**同一条消息里**把整套流程都写完了——

```
... you may provide rapid reasoning and then a direct <answer>.     ← 先抄了指令里的字面标签
<think> … </think>
<python_code> … </python_code>
<tool_response> 60*sqrt(2) </tool_response>                        ← 自己伪造了工具返回
<answer>\boxed{62}</answer>
```

**两处问题**：

1. **指令回声**：prompt 里字面写着 `<answer>` / `<python_code>`，模型开头原样复述 ⇒ TACA 的"可见文本恰好一个动作开头"被打破。我已加 `strip_pre_think_echo`（丢弃首个 `<think>` 之前的全部文本）并记录 `echo_stripped_rate`——**这仍不足以救回**，因为第 2 点。
2. **协议本身**：模型把"思考 → 调工具 → 看返回 → 作答"整条链路当成一次回答写出来（连 `<tool_response>` 都是编的）⇒ 一步里出现两个动作开头 ⇒ TACA 判 `valid=False`。

**⇒ 结论：`Qwen3-4B-Thinking`（不调工具）与 `Qwen2.5-7B-Instruct`（一次写完一步）都不满足 TACA 的单步协议。Plan C1 在现有两个底座上都不可用，按门控不得硬训。**

### 3.5 可选的下一条路（请裁决）

| 方案 | 做法 | 代价/风险 |
|---|---|---|
| **A. 强制单步** | 生成时在第一个动作块结束时截断（`stop`），把回复裁成"一步一个动作" | 改的是装置：模型看不到自己后续内容，但协议得以成立；0.1 GPU·h 可测 |
| **B. 用 TACA 已训 checkpoint** | 若官方发布了 `taca-*` 权重，直接用（它们已被训练成单步协议） | 依赖能否下载（Xet 问题） |
| **C. 换回 SciWorld/MBPP+** | Plan C1 放弃，回到已有环境 | 与 Gemini v7.6 的转向冲突 |

## 4. 产物

- `scripts/birga_projection_compare.py`、`runs/hijack_rl/birga_projection_compare.json`
- `scripts/math_probe.py`、`scripts/b2_math_smoke.slurm`
- `dataset/math_lighteval/train.parquet`（2.99 MB）
- 实验记录：E105
