# 2026-12-29e C1-Diag2：换对模型后 2048 仍截断；**贪心解码是确定性打转**；单卡 HF 吞吐使该实验不可行

基线 `a72c35b`。已 `git pull` 并逐行核对本轮三个合法性信号分离的改动。**C1-Diag2 判 FAIL，未开 C1-Probe。**

---

## 1. 按工作单执行的项

| 项 | 状态 |
|---|---|
| `git pull` 到 `a72c35b` | ✅ |
| 单测（集群 `envs/msh`） | **178 passed, 4 skipped**（外部侧写 83 passed，是环境内测试集不同） |
| 下载 `Qwen/Qwen3-4B-Thinking-2507` | ✅ 12 个文件逐个校验远端 `Content-Length` 一致：3957900840 / 3987450520 / 99630640 |
| 模板 thinking 开关 | 该模型模板**无 `enable_thinking` 参数**，thinking 恒开，且 `add_generation_prompt` 已预填 `<think>` |
| 三信号分离核对 | ✅ 见 §2 |
| C1-Diag2（`--max-new 2048`，4×G8，1 step，eval-n 20） | ⛔ 见 §3，**FAIL 且作业无法在时限内完成** |

## 2. 三信号分离的代码核对（没有发现问题）

- `env_manager.py:100/134` 返回的 `anchor` 就是无历史的原始观测文本（`text_obs`），脚本用 `nobs["anchor"][i]` 取 `obs_after` 是**正确**的。
- `REJECT_RE` 匹配的 `"No known action matches that input."` 是 ScienceWorld 自身的拒绝语；EnvAsScaffold 的 prompt 模板 `prompts/sciworld.py:139/207` 也明写“这句话表示动作非法”。`role`/`q_err` 用它是对的。
- 我们的 prompt 与官方模板**逐字一致**（含 `Valid_actions:` 行与 `example: <action>focus on door</action>`，来自官方 `env_package/sciworld/envs.py:41`）。

## 3. C1-Diag2 结果：**FAIL**

作业 2121462（gpuB，1×H100）15:04:20 起跑，20:36 时主动停机（原因见 §4）。已跑完 3 轮训练 rollout。

### 3.1 原始输出（`runs/hijack_rl/c1diag2_debug_kept.txt`）

prompt 尾部（模板预填）：

```
Now it's your turn to take an action.
You should first reason step-by-step ... MUST be enclosed within <think> </think> tags.
... [Caution!] Start with the following action to start your exploration!
['look around', 'pick up seed jar', 'look around']<|im_end|>
<|im_start|>assistant
<think>
```

生成 2048 token 的完整内容（已整段落盘）：**没有 `</think>`，没有 `<action>`**，在第 2048 token 处被硬截断于半句：

```
... Hmm, maybe the problem is designed so that the agent can tell by looking at the
seeds: if they have both shapes, then the trait is heterozygous. But the agent needs
to know which is dominant. Wait, the problem states that the task is to determine
whether round seed shape is a dominant or recessive trait ... but in the context of
this plant's traits.
```

解析兜底取尾部 20 字符 → 环境回 `No known action matches that input.` → `env_rejected=True`、`parse_fail=True`。**三轮训练 rollout 全部如此**（`tag= False` 3/3）。

### 3.2 8 个数（无法给全，原因见 §4）

| # | 字段 | 值 | 判据 |
|---|---|---|---|
| 1 | `parse_fail_rate` | **1.0**（前三轮 j=0 全部） | <0.15 ❌ |
| 2 | `env_rejected_rate` | **1.0** | <0.50 ❌ |
| 3 | `format_bad_rate` | 1.0（`is_action_valid` 恒 0） | 独立看 |
| 4 | `unavailable_rate` | 1.0 | 独立看 |
| 5 | `hint_turn_frac` | 第 0 轮确实注入了 `[Caution!]`（prompt 已见），未跑完无法给整体值 | — |
| 6 | `frac_degenerate_groups` | 未到（单步未完成） | — |
| 7 | `eval_R` | 未到 | — |
| 8 | 单条 episode 耗时 | **≈11 s/episode-turn**，见 §4 | — |

## 4. 真正的阻塞：单卡 HF generate 吞吐

实测：**32 条轨迹 × 2048 token ≈ 5.5–6.5 分钟/轮**（≈200–220 tok/s，含 8 条一批的 padding 与 ~1.2k 上下文）。

推算（1×H100，HF generate，无 stop）：

| 阶段 | 实测/推算 |
|---|---|
| 15 轮训练 rollout | **90–100 min** |
| eval 20 条（greedy，最多 15 轮） | **≈56 min** |
| 合计（C1-Diag 单步） | **≈150 min > 2.5 h 时限**，且 JSON 只在评估后写盘 ⇒ 超时即全丢 |
| C1-Probe 60 步 + 每 5 步评估 | **≈100 GPU·h** |

**⇒ 这是工作单 §3 的 A/B 路线问题的实测答案：HF generate 不是“慢一点”，而是根本跑不完。vLLM rollout 是硬前提，不是优化项。**

## 5. 两个廉价探针（0.1 MIG·GPU·h）——问题不在预算，在解码方式

用同一份已落盘 prompt，单独做闭合探测（`scripts/probe_cot_len.py`）：

| 预算 | 贪心 | 采样（temp 1.0 / top_p 1.0 / top_k 50） |
|---:|---|---|
| 1024 | ❌ 不闭合 | — |
| 2048 | ❌ 不闭合 | ❌（本次训练 rollout 亦如此） |
| 4096 | ❌ **仍不闭合**（确定性打转） | ✅ **闭合**：`</think>` 在第 ~5979 字符，`<action>` 在第 ~6649 字符；**但之后继续生成到 4096 上限**（空耗 60% 预算） |

**贪心解码对本模型是退化的**：它会沿着同一条推理无限打转（"Wait, …" "Alternatively, …"），预算再大也不收敛。
**⇒ 我们的 `eval` 用 `greedy=True`，这本身就保证 `eval_parse_fail_rate=1.0`，与模型能力无关。**

## 6. 上游代码里还有三处与工作单/论文不一致（按 §7 的“以代码为基准”要求报出）

| 常量 | 工作单写的 | `third_party/EnvAsScaffold/scripts/run_sciworld.sh` 实际 |
|---|---|---|
| 响应预算 | `max_response_length=2048` | **`data.max_response_length=1024`**（第 34 行） |
| `max_thinking_budget` | 800 | **整段被注释掉**（`vllm_rollout_spmd.py:327-354`），是**死开关**，未生效 |
| 评估解码 | —（我们用 greedy） | **`val_kwargs.temperature=0.4, do_sample=True`**（第 56–57 行），不是贪心 |
| `env.history_length` | — | 2（第 63 行）——**我们一致**（`env_manager.py:147` 默认 2） |
| 评估间隔 | 每 5 步 | `trainer.test_freq=5` ✅ 一致 |

含义：**FEEs 的 23.58% 是在 1024 token 预算、非贪心评估下得到的**；这既说明“预算 4096”未必是他们真实设定，也说明“贪心”是我们自己引入的退化条件。

## 7. 我没有做的事（按分工等外部裁定）

1. **没有**跑 `--max-new 4096` 的完整 C1-Diag：按 §4 实测，它需要 ≈5 h，超出 gpuB 时限，且 JSON 会在超时时丢失；
2. **没有**改 prompt（遵守 §2.1 第 3 条）；
3. **没有**把 eval 从贪心改成 0.4 采样、也没有改训练温度——这是实验设定，等你们决定；
4. **没有**实现 vLLM rollout。

## 8. 请裁决的四件事（我建议的处置在括号里）

1. **评估解码**：是否把 `greedy=True` 改成上游的 `temperature=0.4, do_sample=True`？（建议：改。当前贪心使评估指标恒为 0，与模型无关）
2. **响应预算**：按 `run_sciworld.sh` 用 1024，还是用 4096？中间方案是**在 `</action>` 处停止生成**（省掉 §5 那 60% 空耗，但这是相对上游的新增装置，需明示为偏差）。（建议：`stop="</action>"` + 2048，并写明偏差）
3. **是否先做 vLLM rollout**：我建议**先只做 rollout-only 诊断**（不训练、不写 advantage），用 vLLM 测同一 prompt 的吞吐与闭合率，拿到数再决定 C1-Probe 规模。（建议：做，这是唯一能跑完 60 步的路径）
4. **训练温度**：Qwen3 官方对 thinking 模式推荐 0.6/0.95/20，上游 verl 默认是 1.0/1.0/-1。是否对齐 Qwen 推荐？（我的观察：temp 1.0 下 CoT 明显冗长，但没有单变量证据，交由你们决定）

**当前状态**：队列空闲，无作业在跑；模型 `Qwen3-4B-Thinking-2507` 已就位；本轮新增 `scripts/probe_cot_len.py`、`scripts/b2_hijack_sci_c1diag2.slurm`、`scripts/b2_cot_probe*.slurm`，以及脚本内的耗时/显存/完整输出埋点（不改任何实验设定）。等你们指令再开 GPU。
