# 2026-12-29d C1-Diag：`max_new=2048` 仍被 CoT 耗尽；已换成 thinking 模型，但需更大预算或短 CoT

按 `work_order_2026-12-29d.md` 执行。**C1-Diag 判 FAIL，未开 C1-Probe。**

## 1. 已按 C1-Fix 更新

- `git pull` 到 `3878910`；`tests/test_hijack_sciworld.py` + `test_birga.py` 共 **18 passed**（含 10 个新单测）。
- 修好的脚本用 `DEFAULT_MAX_NEW=2048`、官方 `is_action_valid/action_available`、`parse_fail/no_think/cjk`、`A_hint/A_no_hint`、`frac_degenerate_groups`、token-mean 分母、跨 micro-batch 累加、去掉多余 system/尾指令。

## 2. 关键发现：此前用错了模型

- `Qwen3-4B-Instruct-2507` 是 **non-thinking** 模型，官方 README 明确“不生成 `<think>` 块”；它的输出有 `<action>` 但永远没有 `<think>` ⇒ 官方 `is_action_valid` 恒为 0。
- **已下载 FEEs 对齐的 `Qwen/Qwen3-4B`（thinking，8.0GB，三个 shard 与远端 Content-Length 完全一致）**，脚本新增 `--model` 覆盖，重跑 C1-Diag。

## 3. C1-Diag 结果（Qwen3-4B thinking，1 step，4×G8，max_new=2048）

8 个数中只有部分可测（单步未在作业时限内完成，已停机）：

| # | 字段 | 值 | 判据 |
|---|---|---|---|
| 1 | `q_err` | **1.0**（所有 rollout 至少一次非法动作） | <0.50 ❌ |
| 2 | `parse_fail_rate` | **1.0**（首轮） | <0.15 ❌ |
| 3 | `no_think_rate` | 1.0（截断在 `</think>` 之前，等价于无完整 think） | — |
| 4 | `cjk_rate` | 0 | ✅ |
| 5 | `hint_turn_frac` | 未到（单步未完成） | — |
| 6 | `frac_degenerate_groups` | 未到 | — |
| 7 | `eval_R` | 未到 | — |
| 8 | `global_step_count` | 未到 | — |

**原始模型输出**（`MSH_DEBUG_TEXT=1`）：

```
<think>
Okay, let's see. The task is to determine if the round seed shape is a dominant or
recessive trait in the unknown E plant. ... First, I need to figure out how to test
the trait. ... (持续 2048 token，仍在 think 内，未出现 <action>)
```

`parse_action` 只能取尾部 20 字符（`"ound', then 'pick up"`），`tag=False、official_valid=False、available=False`。

## 4. 根因与建议

- **不是模型不会动作，也不是 256 太小**：换成 thinking 模型后，`<think>` 正常出现，但 **2048 token 仍不够**——4B 在 ScienceWorld 的 CoT 会写到 2048 仍未收尾，`<action>` 被截断。
- **FEEs 官方 `max_response_length=2048` 的前提**是他们的 CoT 在这个预算内结束；我们的 4B 在“纯 base + 该 prompt”下更啰嗦。
- 建议按优先级：
  1. **把 `--max-new` 提到 4096**（仍保留 `max_response=2048` 的对照），先测 `parse_fail_rate` 是否降下来；显存/时长会增加；
  2. 或在 prompt 末尾加“**请在 512 token 内完成推理**”，把 CoT 压进 2048；
  3. 或用官方 EnvAsScaffold 的 vLLM rollout（P1），它的截断/重采样策略与 HF generate 不同。

**在 `parse_fail_rate` 降到 <0.15 之前，C1-Diag 不能 PASS，也不应开 C1-Probe。**

## 5. 其他确认

- `train_mgr.global_step_count` 已加进日志字段，但单步未完成，尚无读数；代码里 `reset()` 会把它设为 `training_step`，供下一步核对。
- `ΣÃ` per-group 撤回已确认（−0.018，1.8–3.6%）。
- 测试命令：`PYTHONPATH=$PWD python -m pytest -q tests/test_hijack_sciworld.py tests/test_birga.py` → 18 passed。

## 6. 产物

- 模型：`model/Qwen3-4B/`（thinking，8.0GB）
- 脚本：`scripts/hijack_grpo_sciworld.py`（含 `--model`）、`scripts/b2_hijack_sci_c1diag.slurm`
- 日志：`runs/hijack_sci_c1diag_2121218.{out,err}`（含原始 CoT 与解析失败原因）
