# 2026-12-20（第三轮）：发射路线关闭、外化门是噪声门、以及剩下的唯一信号

> 审阅基线：HEAD = `faa4738`。本轮**含代码改动**（`msh/component_eval.py`、`msh/externalize.py`、
> `scripts/component_accept.py`、`tests/test_protocol_20261218.py`），见 §5。

---

## 0. 结论（四条）

1. **"让模型发出 $a^\star$"这条内化路线已经关闭**——四个独立实验（S3、P0、P0-3 贪心、P1′ lr 扫描到
   1e-4×8 passes）一致。最好情况下 17 个状态里只有 **1 个** `p_emit≥0.05`（0.08），
   其余全部 $\le10^{-8}$；而且 **`prefix_match_tokens = 0` 对所有 adapter 成立**——
   训练到 1e-4 也改不了第一个 token 的分叉。
2. **外化是被噪声门拒掉的，不是组件有害**：k=4 下"任何下降"的零假设期望约 **18 个任务**，
   实测 13–14（**低于**零假设），而门限是 8。已修：加 `--min-regression-delta`、
   噪声底估计 `null_regressions`、以及 `--harm-tolerance` 安全门。
3. **`<RETHINK>` 无效**（NLL +7.8，14/17 更差）→ 放弃方案 C。
   **DPO 也不做**：$a^\star$ 已比失败动作低 446 nats（16/17），但 86% token 重合 + Prop 1 共线 → 梯度本就接近零。
4. **剩下唯一有信号的内化路线是"不写 $a^\star$"的反馈蒸馏**：B 诊断里 3/7 个状态的 help
   让**失败动作**的 NLL 涨了 50–72 nats——即 help 强烈抑制了错误动作，这正是 HinT-SD 要蒸馏的东西。
   但只有 7 个状态有 `help_text`。

---

## 1. 逐项证据

### 1.1 lr 扫描：发射壁垒与动作长度成正比

`runs/b2/s3/lr_scan/action_metrics.json`（action-only、8 passes、LoRA r16 α32、17 个受训状态）：

| adapter | NLL/token | argmax 命中 | 中位总 NLL | `p_emit≥0.2` | `prefix_match>0` |
|---|---:|---:|---:|---:|---:|
| θ0 | 0.9667 | 83.4% | 274 | 0 | **0** |
| 3e-6 | 0.9124 | 84.2% | 266 | 0 | **0** |
| 1e-5 | 0.8708 | 84.4% | 248 | 0 | **0** |
| 3e-5 | 0.7828 | 85.1% | 227 | 0 | **0** |
| **1e-4** | **0.7011** | **86.1%** | **190** | 0 | **0** |

指标随 lr 单调改善，但**离"能发出"差一到两个数量级**。要达到 `p_emit≥0.2`，
总 NLL 必须 ≤ 1.61 nats，即 per-token ≤ 1.61/token 数：

| 状态 | token | 需要 per-token | lr1e-4 实测 | 差距 | p_emit |
|---|---:|---:|---:|---:|---:|
| 5e3a9d2_6 | 145 | 0.0111 | **0.017** | **1.6×** | **0.080** |
| cf6abd2_1 | 40 | 0.0402 | 0.406 | 10× | 9e-8 |
| 9a1c4e2_3 | 56 | 0.0287 | 0.333 | 12× | 8e-9 |
| h1b6e2f_3 | 66 | 0.0244 | 0.386 | 16× | 8e-12 |
| 302c169_2 | 50 | 0.0322 | 0.660 | 21× | 5e-15 |
| 60d0b5b_3 | 140 | 0.0115 | 0.893 | 78× | 5e-55 |
| 82e2fac_1 | 240 | 0.0067 | 1.038 | 155× | 7e-109 |
| 22cc237_3 | 553 | 0.0029 | 0.940 | **323×** | 1e-226 |

**结论**：发射壁垒随动作长度线性增长。**只有"短动作 + 低 ℓ"才可能内化**，
而这类状态（$\ell\le25$ 的 4 个）θ0 本来就已经能解 31.2%——收益天花板约 +2.5pp，低于 MDE 3.6pp。

### 1.2 第一个 token 永远分叉，训练改不了

`prefix_match_tokens = 0` 对**全部 5 个 adapter** 成立：teacher forcing 下第 0 个 token 的 argmax
与 $a^\star$ 不同，训练到 lr 1e-4 × 8 passes 也不变。这解释了为什么贪心评测里 MSH 反而更差
（17 受训状态 5.88% vs warm 17.65%）——**模型从来没有真正开始写 $a^\star$**。

### 1.3 外化门是噪声门（量化）

`component_eval.compare_outcomes` 把**任何** per-task 下降都算作 regression。
在 k=4、per-task 率 0.25 时，一个**完全没有效果**的组件也会让约 32% 的任务"变差"
（我用 60 个任务的均匀率模拟：零假设期望 **17.6 个**；`min_regression_delta=0.5` 时降到 **1.2 个**）。
集群实测 13–14 个（premature 13、endpoint 14），**低于零假设**——组件并不有害，
但门限是 `int(0.10 × 84) = 8`，所以被拒。

同时 `decide` 要求聚合 CI 下界 > 0：一个只修 3 个失败模式的组件，
在 84 题（且与 train 族级不相交）上**不可能**把聚合 CI 拉过零。

**这是 H 永远为空的真正原因**，与组件质量无关。

### 1.4 B 诊断的正确解读

集群报"help 让 a_fail 的 NLL 平均 +25.4，0/7 下降"。注意方向：
**失败动作变得不那么可能，正是我们想要的**（$\delta=\log\pi(a_{\text{fail}}|h,f)-\log\pi(a_{\text{fail}}|h)<0$
说明"带反馈的自己"避开了错误动作）。3 个状态变化 +50~+72 nats（强信号），4 个为 0（help 与该失败无关）。
→ HinT-SD 式蒸馏有信号，但需要**先给全部 17 个状态生成反馈文本**（L4 记录目前没有 `help_text`）。

---

## 2. 路线的重新判断

| 路线 | 状态 | 依据 |
|---|---|---|
| 内化·发射 $a^\star$ | **关闭** | 4 个实验；发射壁垒 1.6×–323×；首 token 永不分叉 |
| 内化·反馈蒸馏（不写 $a^\star$） | **唯一剩余信号** | B 诊断 3/7 强信号；文献里 AppWorld+Qwen3-4B 唯一翻倍配方（9.74→18.46） |
| 内化·偏好（DPO） | 关闭 | chosen 已优于 rejected 446 nats（梯度≈0）+ Prop 1 共线 |
| 内化·重审标记 | 关闭 | NLL +7.8，14/17 更差 |
| **外化（H）** | **最有希望，但门要重做** | 组件质量未知（缺触发率），门是噪声门 |

**性能最大化的现实路径**：外化（唯一有望超过 MDE）+ 反馈蒸馏（唯一还有信号的内化）。

---

## 3. 下一步实验

### P1 — 用修好的门重跑外化（~3 GPU·h，最高优先）

**分两次跑 `component_accept`**（同两个候选）：

1. **机制门**：在 **22 个面板失败状态**上跑（组件就是从这些状态来的）——
   判据：组件必须在这批状态上把成功率抬起来，且**触发率 > 0**；
2. **安全门**：在 **dev_sel 84** 上跑，参数
   `--min-regression-delta 0.5 --harm-tolerance 0.02`，
   判据：CI 下界不得低于 −2pp，且大幅退化（≥0.5 的下降）任务数 ≤ 门限。

**必须同时报触发率**：`RecoveryHook` 有 `counts`/`fired`，但它们在 worker 进程里，
没有写回轨迹 meta（prompt 规则更是完全没有计数）。**没有触发率，"0.0pp"是不可解释的**——
组件可能一次都没触发。需要把 firing 写进 `traj.meta`（见 §5 的待办）。

### P2 — 给 17 个状态生成反馈文本，重跑 B 诊断（教师调用 + 一次前向，很便宜）

把每个状态的 L4 教师动作转成 ≤3 句自然语言纠正反馈（HinT-SD 的 analyzer 模板），
存成 `help_text`；然后在**全部 17 个状态**上重算
$\delta=\log\pi(a_{\text{fail}}|h,f)-\log\pi(a_{\text{fail}}|h)$。

- 若多数状态 $\delta\ll0$ → 实现 HinT-SD 式 token 级反向 KL
  （在**学生自己原来那个失败动作的 token** 上，$D_{\mathrm{KL}}(\pi_\theta(\cdot|h,a_{<t})\,\|\,\mathrm{sg}[\pi_\theta(\cdot|h,f,a_{<t})])$；
  LoRA 仅 q,v r32 α64 dropout 0.05、lr 3e-6、15 epochs）。
- 若多数 $\delta\approx0$ → 内化通道整体降级为论文里的负结果分析。

### P3 — 把"发射壁垒"写成正式结果

§1.1 的表本身就是论文里一张有价值的图：**内化的可行域由动作长度与 $\ell$ 共同决定，
且可行域里的状态恰好是学生本来就会的状态**（corr(log ℓ, θ0 成功率) = −0.415）。

### 明确不做

- 任何"让模型发出 $a^\star$"的变体（lr、passes、rank、视图都已扫过）。
- `<RETHINK>`、单轮 DPO、扩面板。

---

## 4. 已实现的代码改动（本次提交）

| 文件 | 改动 |
|---|---|
| `msh/component_eval.py` | `null_regressions(base_rates, min_regression_delta)`：模拟"完全无效的组件"会产出多少 regression（噪声底）；`compare_outcomes(..., min_regression_delta=)`：只有下降**超过**阈值才算 regression，并把 `null_regressions` / `n_regressions_any` 写进结果与 notes |
| `msh/externalize.py` | `EvalComparison` 新增 `null_regressions` / `n_regressions_any`；`decide(..., harm_tolerance=)`：给定时把"要求 CI 下界为正"改成"CI 下界不得低于 −tolerance"（安全门），默认行为不变 |
| `scripts/component_accept.py` | `--min-regression-delta`（默认 0，行为不变；建议 0.25/0.5）与 `--harm-tolerance`；结果里输出 `null_regressions` 与 `n_regressions_any` |
| `tests/test_protocol_20261218.py` | 新增噪声底测试（k=4 下"任何下降"的零假设期望远大于门限；0.25 的翻转在 `min_regression_delta=0.25` 下不算 regression）。本机 `40 passed / 4 skipped` |

**仍待实现（需要集群侧确认接口）**：把 harness 的触发计数写回轨迹 meta
（`RecoveryHook.counts/fired` + prompt 规则的注入次数），否则外化接受测试无法解释。

---

## 5. 请回填 / 确认

1. `component_accept` 两个候选的**完整输出 JSON**（含逐任务成功率），以及组件文本与 trigger pattern。
2. 组件在 dev_sel / 面板上的**触发率**（现在完全没有）。
3. 22 个状态里 5 个 multi_step 的迭代修复结果（`iterations`）。
4. 上轮问题仍未答：8 个 L4 状态的最优档是否 `verify.replay_success=False`？
5. P0′ 的 `p0prime_forward_theta0.json`（未提交），B 诊断只有 7 个状态的汇总。

---

## 6. 论文叙事（第三次修订，证据已足）

三条实证结论，每条都有可复算的数字：

1. **内化存在可行域，且可行域被两头挤压**：
   $\ell$ 小 → 学生本来就会（θ0 31.2%，内化收益小）；$\ell$ 大 → 动作发不出来
   （发射壁垒 1.6×–323×，首 token 永不分叉）。corr(log ℓ, θ0 成功率) = −0.415。
2. **因此关键不是"要不要内化"，而是把每个失败状态精确分到内化侧 / 外化侧**——
   MSH 的贡献是这条按 $\ell$ 的分流规则 + 两侧各自的最优实现
   （内化用反馈蒸馏而非模仿动作；外化用粗类簇合成可部署组件）。
3. **固定档基线把两侧混在一起**：对 $\ell$ 大的状态做无效模仿（L4-only ≈ AHEAD/CausalFlow 那一类），
   对 $\ell$ 小的状态做低收益重复。

这个叙事比"三方协同进化"更可检验，也解释了为什么 A 线与 B 线的内化实验全部为空。
