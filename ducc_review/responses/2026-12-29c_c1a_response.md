# 2026-12-29c C1-0 / C1-A：路线与探针执行情况（P2 已跑，但动作生成不可用，探针不可解释）

按 `work_order_2026-12-29c.md` 执行。**未开 C1-B。**

## 1. C1-0：`max_steps` 语义（最高优先）

`train.sh` 里 `env.max_steps=$MAX_STEPS`（SciWorld=15，BFCL=50）传进 `rollout_loop.py:340`：

```python
for _step in trange(self.config.env.max_steps):
```

**它是单条 episode 的最大交互步数，不是训练步数。** 训练步数是 `trainer.total_training_steps=200`（`train.sh` 最后一行）。
⇒ **15/50 不阻碍对齐 FEEs Fig.6 的 200 训练步。**

## 2. C1-A 路线：选 P2，已实现并试跑，但动作生成不可用

### 2.1 已完成的 P2 工程

- 新增 `scripts/hijack_grpo_sciworld.py`：把 EnvAsScaffold 的 SciWorld（V7/V8）接到我们单卡 HF+LoRA GRPO 上；多轮 rollout、token-level loss、`A_err/A_rec/A_clean/q_err/ΣÃ/grad_norm` 逐步落盘。
- 依赖：`scienceworld`（编辑安装）、`omegaconf`、`gymnasium`、`py4j` 已装入 `envs/vllm`。
- **计算节点没有 Java**：把 login 的 JDK 复制到 `MSH/tools/java`（107MB），slurm 里设 `JAVA_HOME/PATH`；JVM 加 `-Xmx512m` 防止 160 个 JVM 撑爆作业内存。
- **评估分块**：128 个评估 env 一次建会 OOM，改为每 32 个一组、跑完关闭。

### 2.2 试跑结果（两个 arm 各跑到 5–6 步，未到 step10 评估）

| arm | step | R_train | A_err | A_rec | q_err |
|---|---:|---:|---:|---:|---:|
| V7 consistent | 1 | .219 | −.015 | 0 | .59 |
| | 2 | .063 | −.002 | ~0 | .97 |
| | 3 | .313 | +.011 | +.027 | .66 |
| | 4–6 | **0** | 0 | 0 | .91–1.00 |
| V8 inconsistent | 1 | .219 | −.014 | 0 | .72 |
| | 2 | .156 | **−.160** | **−.279** | .97 |
| | 3 | .156 | +.022 | −.018 | .56 |
| | 4–5 | 0–.06 | ~0 | ~0 | .91–.94 |

**问题**：从第 4–6 步起 `R_train→0`、`q_err→1`，模型退化成输出非法动作（空串/`<pocket>` 等），优势全 0、梯度 0，训练无法继续。V8 仅在 step2 出现过一次 `A_rec=−0.279`（满足左区阈值），但 **1/5 步 = 20% < 30%**，且后续消失，不能算病灶证据。

**⇒ C1-A 在当前 P2 下不可解释**：不是“没有病灶”，而是策略生成的动作本身大多非法，探针测不到信用结构。继续跑到 40 步只会得到 R=0、A=0 的噪声。

## 3. 判断与建议

- P2 的**环境侧**已跑通（SciWorld reset/step、V7/V8 hint 切换、Java、内存都解决）；**卡在模型侧**：4B-Instruct-2507 在 ScienceWorld 的自由文本动作上输出不合法的比例过高，且 GRPO 在 4 prompts×G8、40 步的小配置下没有足够混合组来学习格式。
- **建议改 P1**：用 EnvAsScaffold 官方 verl 训练器 + 8 GPU 跑原配置（全参数、train_batch16×G8、200 步）。这是唯一与 FEEs 已发表设置对齐的路径；需要 8 张 H100 和安装 `flash-attn`/`verl` 依赖。
- 若坚持单卡 P2，则需要先给模型做**动作格式 warm-start（少量 SFT/few-shot）**，让 `q_err` 降到可训练范围；否则 C1-A 不可解释。

## 4. 确认与撤回

- **确认撤回**：per-group `ΣÃ` 实测约 **−0.018**（biStrat/biFull 6 run 均值），相对优势量级 0.5–1.0 约 **1.8–3.6%**，不是 15–30%；6 run 符号混杂，不构成系统性偏移。
- **确认 C1 门控**：用曲线一阶差分 $\sigma_\Delta$（Arm2/Arm1 ≥1.5、2/2 seed 同向），不用端点 3.0pp；STOP 条件按 §3.3。
- **确认顺序**：C0-3 先于 C0-2；C0-2 等路线（P1/P2-warmstart）确定后再写。

## 5. 产物

- `scripts/hijack_grpo_sciworld.py`、`scripts/b2_hijack_sci_c1a.slurm`、`scripts/b2_hijack_sci_smoke.slurm`
- 试跑数据：`runs/hijack_rl/sci_c1a_{consistent,inconsistent}.json`（各 5–6 步）
- 便携 Java：`tools/java/`
