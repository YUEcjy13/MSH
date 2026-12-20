# 2026-12-20（第四轮）：H1 被接受却在面板上有害——触发器过宽，缺 retention 门

> 审阅基线：HEAD = `7f86dc3`。本轮**含代码改动**（新增 `msh/triggers.py`、`scripts/audit_trigger.py`；
> `scripts/component_accept.py` 加 retention 门；`tests/` 2 个新测试），见 §4。

---

## 0. 结论

门修好之后，H1 第一次真的被接受了（`wrong_endpoint_or_param` prompt_rule，
安全门 dev_sel 84：+1.49pp、0 个 >0.5 退化）。但 32 面板 H0/H1 评测显示 **H1 有害**：
H0 18.75% → H1 **13.28%**（−5.47pp，CI [−1.67,+12.5]），触发 21–33 次/32-task seed。

**这不是矛盾，而是暴露了第三个缺口**。把三个门的结果放在一起算：

| 门 | 任务 | 结果 |
|---|---|---|
| 机制门 | 22 个失败状态 | **+2.27pp**（4 改善 / 2 退化） |
| 安全门 | dev_sel 84 | **+1.49pp**，0 个 >0.5 退化 |
| 面板 | 32 任务 | **−5.47pp** |

反解 10 个"θ0 已能解"的状态：$32\times(-5.47) - 22\times(+2.27) = -224.9$ pp·任务
→ 这 10 个任务上是 **−22.5pp**（约 33% → 11%）。与 H0=18.75%、H1=13.28% 完全自洽。

**组件在它该起作用的地方略有帮助，在学生本来就会的地方严重干扰。**
触发率 0.65–1.03 次/任务 说明触发器几乎到处命中——`infer_trigger_patterns`
只要求 token 在**失败**观测里出现率 ≥60%，从不检查**成功**轨迹上的出现率，
所以 `Output` / `error` / `Traceback` / 常见 API 名都会入选（这正是 12-18 审阅 P1 里那条，
现在第一次有了实证）。

---

## 1. 需要补的两件事

### 1.1 触发器特异性（离线、零 GPU）

在跑任何接受 rollout **之前**检查：pattern 在失败观测上的命中率 vs 在**成功轨迹**观测上的命中率。

判据（已实现）：`fire_rate_success ≤ 0.10` 且 `lift = fail/success ≥ 2.0` 且在失败侧确实命中。
E17 那个组件的 pattern 在成功轨迹上几乎必然高频命中，**零 GPU 就能拒掉**。

```bash
python -m scripts.audit_trigger \
  --candidates runs/b2/s3/ext_accept/candidates.json \
  --fail-rollouts   runs/b2/s3/panel_msh_warm_s100/rollouts \
  --success-rollouts runs/b2/warm/seed100 \
  --max-success-fire-rate 0.10 --min-lift 2.0 \
  --out runs/b2/s3/ext_accept/trigger_audit.json
```

（接受门的 rollout 现在已落盘，可以直接复用。）

### 1.2 retention 门（第四个门）

`component_accept` 新增 `--retention-task-ids` / `--retention-tolerance`：
在"学生本来就能解"的任务上再跑一次 base vs H1，**配对 CI 下界不得低于 −tolerance**。
这一步会正确拒绝 E17 这个组件——它的机制门与安全门都是正的。

建议的完整接受规则（四门，缺一不可）：

| 门 | 任务 | 判据 |
|---|---|---|
| ① 触发器特异性 | 离线观测 | 成功侧命中率 ≤10%、lift ≥2 |
| ② 机制门 | 组件来源的失败状态 | 成功率上升（点估计 >0） |
| ③ 安全门 | dev_sel | CI 下界 > −2pp，大幅退化数 ≤ 门限 |
| ④ **retention 门** | **θ0 已能解的任务** | **CI 下界 > −2pp** |

---

## 2. 方法层面的修正：组件必须"只在失败签名出现时"生效

现在的组件虽然 kind 标成 `prompt_rule`，实际是通过 `RecoveryHook` 按 pattern 注入观测的
（`harness.prompt_suffix` 会跳过带 pattern 的组件，`hook_spec` 会收它）。所以 kind 标签是装饰性的，
真正决定行为的是 `trigger.error_pattern` 的宽窄。

三个直接后果，值得写进方法：

1. **`Externalizer.propose` 的 prompt_rule 强制转换被 synthesizer 绕过**：
   `externalize.py:253` 把 `prompt_rule → check_hook`，但紧接着 `:261`
   `kind = str(synth.get("kind") or kind)` 又把它改回 `prompt_rule`。
   注释里写的"prompt_rule 只在调用方提供了 task_features 时允许"**没有对应代码**——
   只检查了 `pattern` 是否为空。
2. **注入提示会干扰本来正确的轨迹**：这是 HAD 那条结论的镜像
   （硬屏蔽比提示差 8.2 点；这里提示在正确轨迹上反而有害）。
   因此组件的验收必须包含 retention，而不是只看"修好了多少失败"。
3. **宽触发器 = 伪装的全局规则**：设计文档 §9 明令"不能出现全局无条件 prompt 规则"，
   但没有任何机制在运行时或接受时检查它——现在有了（§1.1）。

---

## 3. 下一步

### P1 — 零 GPU：跑触发器审计（最高优先）

用已落盘的 rollout 审两个候选。若 `wrong_endpoint_or_param` 如预期被判过宽，
**直接用更窄的 pattern 重新合成候选**（教师 synthesizer 提示里要求
"pattern 必须只出现在失败观测里，不得匹配 Output/Traceback/常见 API 名"），再走四门。

### P2 — 重新合成 + 四门（~6 GPU·h）

候选重合成后跑：机制门（22 状态）+ 安全门（dev_sel 84）+ retention 门
（面板 10-pass + warm-start 抽 30 个已解任务），最后 32 面板 H0/H1 复核。

### P3 — 若仍然过宽：改成"结构化触发"

用**失败签名本身**（`failure_signature`，即 k\* 处的观测）做精确匹配，
或用"观测里出现 API 错误码 + 上一动作未完成目标"这类复合条件，
而不是单词 token。这需要把 `RepairEvidence.failure_signature` 一起传给 synthesizer。

### 明确不做

- 不放宽门去"接受"这个组件；它是负收益。
- 不进 S4：H 臂还没有一个通过四门的组件。

---

## 4. 已实现的代码改动（本次提交）

| 文件 | 改动 |
|---|---|
| `msh/triggers.py`（新） | `observation_texts` / `fire_rate` / `trigger_specificity` / `load_observations` / `audit_candidates`：离线比较 pattern 在失败观测与成功轨迹观测上的命中率，输出 `fire_rate_fail` / `fire_rate_success` / `lift` / `ok` / `reasons` |
| `scripts/audit_trigger.py`（新） | CLI：候选 JSON + 失败/成功 rollout 目录 → 特异性审计，纯 CPU |
| `scripts/component_accept.py` | `--retention-task-ids` / `--retention-tolerance`：第四个门（retention），结果里输出 `retention` 段；不通过则 `reason="retention_drop"` |
| `tests/test_protocol_20261218.py` | 2 个新测试（宽 pattern 被拒 / 窄 pattern 通过 / 从轨迹 json 读观测）。本机 `42 passed / 4 skipped`（唯一失败项仍是本机缺 `jinja2`） |

---

## 5. 请回填 / 确认

1. 两个候选的**完整 JSON**（含 `trigger.error_pattern` 与文本）——特异性结论需要它。
2. `panel32_h1/matrix.json` 的逐任务成功率（确认 −22.5pp 集中在 10 个已解任务上）。
3. H1 在面板上的**触发分布**：按任务列出触发次数（哪些已解任务被触发了几次）。
4. `safety_devsel84_audit_H1.json`（含 dev_sel 逐任务与 retention 段）。

---

## 6. 对整体路线的判断（不变，但更清晰）

- **内化**：发射路线已关闭；反馈蒸馏（HinT-SD）仍是唯一有信号的方向，但需要先给 17 个状态生成反馈文本。
- **外化**：方向成立，但**组件质量由触发器特异性决定**，而不是由文本质量决定。
  现在的门只看"平均效果"，看不出"在已解任务上干扰"这件事——四门补齐后才有可用组件。
- 论文里这反而是一条有价值的结论：**外化组件的收益上界由"它多经常在不需要它的时候出现"决定**，
  与 MSH 的 $\ell$ 门（内化侧）是对称的一条判据。
