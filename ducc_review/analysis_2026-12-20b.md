# 2026-12-20（续）：P0-3/P0-4 的机制结论、方法重构与下一步

> 审阅基线：HEAD = `b05a4ac`。本轮**含代码改动**（`msh/taxonomy.py`、`msh/preference.py`、
> `scripts/train_sft.py`、`tests/test_protocol_20261218.py`），见 §6。
> 所有数字从 `runs/b2/s3/` 的已提交产物复算。

---

## 0. 结论（三条）

1. **内化通道被两头挤压，这是结构性的，不是调参问题。**
   实测 corr($\log\ell$, θ0 成功率) = **−0.415**：$\ell\le25$（可内化）的 4 个状态 θ0 已经能解
   **31.2%**，$\ell>100$（不可内化）的 9 个状态 θ0 只有 **1.4%**。
   也就是说——**学生本来就会的，内化了没多少收益；学生真不会的，内化不了。**
2. **当前内化实现不仅无效，而且有害**：受训的 17 个状态 msh 低于 warm_only
   （采样 12.50 vs 14.71；贪心 5.88 vs 17.65）。机制已定位：$a^\star$ 与学生自己的动作
   **内容高度重合**（teacher forcing 下 argmax 命中中位 86%），但 32/33 个在**第 0 个 token** 分叉；
   对整段 $a^\star$ 做 SFT，等于把模型推向它已经同意的那 80% 的**任意 token 实现**。
3. **外化通道在结构上不可能触发**：22 个状态产生了 **19 个自由格式细类**，最大簇只有 2 个状态
   < `Externalizer(n_min=3)`。这与接受门无关——**它从来没有过一个可外化的簇**。
   换成粗类 taxonomy 后，22 个状态聚成 **5 个 ≥3 的簇**（覆盖 17 个状态）。

**因此性能最大化的杠杆现在是外化（贡献 2），不是内化（贡献 1）。**
把 $\ell>100$ 的 9 个状态从 1.4% 拉到哪怕 50%，在 32 面板上就是 **+13pp**（MDE≈3.6pp）；
而把 $\ell\le25$ 的 4 个状态内化到极致，上限也只有 **+2.5pp**（低于 MDE）。

---

## 1. P0-3 / P0-4 的新证据

### 1.1 贪心解码也不支持 MSH，而且更差

| 子集 | n | θ0 | warm | MSH | L4 |
|---|---:|---:|---:|---:|---:|
| 32 面板 | 32 | 15.62 | 18.75 | 18.75 | 15.62 |
| **17 受训** | 17 | 11.76 | **17.65** | **5.88** | 11.76 |
| 15 无修复 | 15 | 20.00 | 20.00 | 33.33 | 20.00 |

MSH−warm 在受训状态上 **−11.76pp**；面板上那 +13.3pp 的"增益"仍然来自没有修复数据的状态。
**采样与贪心两个口径都指向同一结论：修复数据让受训状态变差。**

### 1.2 逐档 $\ell$ 表（33 个 replay-clean 档）

| 量 | 值 |
|---|---|
| $\ell=-\log\pi_{\theta_0}(a^\star)$ | min 1.2 / p25 39.8 / 中位 **142** / max 812 |
| $\ell\le25$ / $\le50$ / $\le100$ / $\le200$ | 6 / 10 / 15 / 19 个档 |
| 有任一档 $\ell\le25$ 的状态 | **4/17** |
| 有任一档 $\ell\le100$ 的状态 | 8/17 |
| 训练后 $p_{\text{emit}}\ge0.2$ 的档 | **1/33** |
| argmax 命中率 | min 67% / 中位 **86%** / max 100% |
| **第 0 个 token 就分叉** | **32/33** |

**这张表同时说明了两件事**：

- 发出概率极低（$\ell$ 中位 142）；
- 但内容高度重合（argmax 命中 86%）——**$a^\star$ 就是"学生自己想写的东西，改了少数 token"**。

第二条是本轮最重要的机制发现。它解释了为什么"整段 SFT"有害：梯度里 80% 是在把模型推向一个
它本来就同意、但 token 实现是任意的序列；只有 20%（含开头那个真正不同的 token）是有信息的。

### 1.3 选档规则不是瓶颈

`argmin ℓ` 与现行 `argmin κ_pt` 相比，**只有 1/17 个状态会改变档位**（cf6abd2_1：L0→L2，
$\ell$ 2.6→1.2、$\hat Q$ 0.25→0.75、argmax 命中 97.5%→100%）。
所以"按 $\ell$ 选档"是一个正确但**收益很小**的修正；真正的瓶颈是**阶梯产出的动作本身**。

### 1.4 $k^\star$ 很早，不是"走不到那个状态"

$k^\star$ 分布：1,1,2,4,5,5,6,7,8,9,9,9,10,10,10,11,11,11,11,12,13,15 —— **中位 9，最大 15**（`max_steps=40`）。
所以 $P(\text{reach }k^\star)$ 不是主要瓶颈；瓶颈确实在 $P(\text{emit }a^\star)$。

### 1.5 细类 taxonomy 让外化在结构上不可能

`msh/ladder.py:46` 让定位器自由输出 `snake_case` 类别，结果 22 个状态 → 19 个不同标签，
最大簇 2 个状态 < `n_min=3`。**贡献 2 从来没有过一个可外化的簇。**

---

## 2. 机制结论

$$P(\text{成功}) = \underbrace{P(\text{走到 }k^\star)}_{\text{中位 9/40，不是瓶颈}} \times \underbrace{P(\text{在该状态发出 }a^\star)}_{\text{瓶颈，且当前训练让它更糟}} \times \underbrace{P(\text{续写完成}\mid a^\star)}_{\hat Q \approx 0.64,\ \text{不是瓶颈}}$$

而内化通道的**可行域**由 $\ell$ 决定，并且被两头挤压：

| 区域 | 状态数 | θ0 成功率 | 内化可行性 | 边际收益 |
|---|---:|---:|---|---|
| $\ell\le25$ | 4 | **31.2%** | 可行（4 个状态全在 25 nats 内） | 小（本来就常做对） |
| $25<\ell\le100$ | 4 | ~6% | 需要提高剂量 | 中 |
| $\ell>100$ | 9 | **1.4%** | 不可行（$p_{\text{emit}}\le10^{-44}$） | **大，但只能靠外化** |

这就是为什么"内化 vs 外化"不是二选一，而是**必须按 $\ell$ 分流**：
MSH 的价值恰恰在于把状态**精确地分到两侧**，而固定档基线（L4-only / AHEAD / CausalFlow 那一类）
把两者混在一起——它对 $\ell>100$ 的状态做的是无效的模仿，对 $\ell\le25$ 的状态做的是低收益的重复。

---

## 3. 方法重构（两条轨道）

### 3.1 轨道 A（内化）：从"模仿整段 $a^\star$"改成"只学差异"

已实现数据侧（§6）：

- **`msh/preference.py::diff_spans`**：$a^\star$ 与学生自己在 $k^\star$ 的动作做词级 diff，
  返回 $a^\star$ 中**真正不同**的字符跨度。实测这些动作的 argmax 命中 86%，所以差异只有 ~14% 的 token。
- **edit-only SFT**：`assistant_loss[].spans` 已被 `SFTDataset` 支持，只监督差异 token（外加 `<|im_end|>`）。
  好处：梯度集中在真正的决策上，不再把模型推向任意 token 实现；而且**不需要新 trainer**。
- **偏好学习**：同一上下文下的 `(chosen=a*, rejected=a_own)` 对，DPO/RPO 只需要模型**偏好**修复，
  不需要逐字复现——这正好对应"内容重合 86%、开头不同"的形态。配方见 §5（文献调研）。

**门与剂量**：`ℓ ≤ τ_int` 才内化（当前剂量下 $\tau_{\text{int}}\approx25$），`repair_share` 提到 0.25。
**验收指标要换成机制指标**：`p_emit` / `--greedy-match` 的 argmax 命中率与首次失配位置，
而不是任务成功率（后者在 4–8 个状态上根本没有功效）。

### 3.2 轨道 B（外化）：粗类 taxonomy + 按 $\ell$ 分流

已实现（§6）：`msh/taxonomy.py` 提供 9 个粗类与确定性关键词映射，
**不需要重跑阶梯**就能把现有 `repairs.json` 重新聚类。实测 22 个状态：

| 粗类 | n | 状态（$\kappa_{\text{total}}$） |
|---|---:|---|
| auth_or_token | 4 | 302c169_2(21)、9a1c4e2_3(21)、b0a8eae_1(34)、82e2fac_1(290) |
| incomplete_aggregation | 4 | f8c2e5b_6(92) + 3 个 multi_step |
| **premature_completion** | **3** | 22cc237_3(**807**)、29caf6f_1(**617**)、s6d9a3f_5(**435**) |
| wrong_endpoint_or_param | 3 | 60d0b5b_2(330)、771d8fc_3(300) + 1 个 multi_step |
| wrong_output_format | 3 | f4a7c2d_1(27)、h1b6e2f_3(1.4) + 1 个 multi_step |
| wrong_filter_or_selection | 2 | 2a163ab_3(443)、692c77d_1(489) |
| wrong_write_semantics | 2 | 5e3a9d2_6(41)、cf6abd2_1(1.4) |
| wrong_action_choice | 1 | 60d0b5b_3(11) |

**`premature_completion` 是最理想的外化簇**：3 个状态全是 $\ell>400$ 的 L4（内化无望），
失败模式高度一致（"过早宣布失败/完成"），正是**一条 prompt 规则或动作前检查**能覆盖的。

还需要放开三处（都是本轮之前就诊断过的）：
1. `profile.deployable_d1` 要求簇内**全是 L2** → 改成"簇内 L2 占比 ≥ 阈值且无 L4"；
2. `Externalizer.decide(max_regression=0)` → 按噪声预设（dev_sel 30–84 题单题翻转很常见）；
3. `ext_gain` 必须写回 profile，否则路由每轮都当作"未测"。

### 3.3 分流规则（把两条轨道接起来）

```
ℓ(a*) ≤ τ_int                      → 内化（edit-only / 偏好学习）
ℓ(a*) >  τ_int 且 粗类簇 ≥ n_min   → 外化（Externalizer → component_accept → H1）
其余                                → defer（下一轮重评，θ 变强后 ℓ 会下降）
```

---

## 4. 下一步实验（按"能否产生可测差异"排序）

### P0′ — 三个纯前向诊断（**零训练**，~1 GPU·h，最先做）

全部只需要在现有 33 条记录上做前向，不需要任何新数据或新 rollout：

| 诊断 | 做法 | 判据 |
|---|---|---|
| **C：重审标记** | 在失败前缀后预填一个 `<RETHINK>` 标记，再测 $a^\star$ 的 NLL / argmax 命中率 | 若 NLL 从 142 nats 掉到几十、命中率 86%→95%+，说明"第 0 token 分叉"是**推理锁定**，标记本身就是解法（ReActOPSD 实测把合适动作率 8.17%→78.85%） |
| **B：反馈信号** | 算 $\delta=\log\pi_{\theta_0}(a_{\text{fail}}\mid h,f)-\log\pi_{\theta_0}(a_{\text{fail}}\mid h)$，$f$ 用该档的 `help_text` | $\delta$ 普遍为正 → "带反馈的自己"更接近正确动作，方案 B 有信号；$\delta\approx0$ → 直接放弃 |
| **D：偏好可行性** | 算 $\Delta=\log\pi(a^\star)-\log\pi(a_{\text{fail}})$ 与 CHES（chosen/rejected 隐状态相似度） | 我们的 pair 有 86% token 重合，是 likelihood displacement 高危区；$\Delta$ 若已普遍 >0，DPO 梯度本来就接近零 |

### P1′ — 配方扫描（~4 GPU·h，**用动作级指标，不用任务成功率**）

我们的成功率信号（12.50 vs 14.71，n=17）分辨不了任何配方差异。改用 held-out 动作级指标：
**warm-start 数据上的 KL 漂移 + 同一批状态上 greedy 动作改变率 + $a^\star$ 的 NLL/argmax 命中率**。

| 维度 | 取值 |
|---|---|
| lr | **3e-6 / 1e-5 / 3e-5 / 1e-4**（我们现在的 5e-5+1 epoch 在文献区间之外；AppWorld 配方用 3e-5×8 passes 或 3e-6×15 epochs） |
| 视图 | 整段 CE（现状）/ **`--action-only`**（只监督代码块）/ **edit-only**（`spans`，只监督分叉 token） |
| 固定 | LoRA r=16 α=32 全 linear、clip 1.0、wd 0.01、warmup 2 步、8 passes |

**先跑 lr 扫描**（固定数据），否则无法区分"配方无效"和"lr 没调"——这是文献里 4B 级 LoRA 最常见的坑。

### P2 — 外化首轮（最高优先，~5–8 GPU·h，**唯一有望超过 MDE 的方向**）

1. 用 `msh.taxonomy` 重聚类现有 `repairs.json`（CPU，秒级）→ 5 个 ≥3 的簇；
2. 对 `premature_completion`（3 状态，$\ell>400$）与 `wrong_endpoint_or_param` 先提候选组件；
3. 放宽 D1（簇内 L2 占比 ≥ 阈值）与 `max_regression`，跑 `component_accept`（dev_sel 84 × k=4，场景聚类 bootstrap）；
4. 产出 H1，评 32 面板 + dev_sel 的 H0/H1 两格。

### P3 — 若 P0′/P1′ 指向"不写 $a^\star$"：HinT-SD 式 token 级反向 KL

只保留 $k^\star$ 定位，把 L4 的"教师写整段动作"换成"教师写 ≤3 句纠正反馈 $f$"，训练目标改成
在**学生自己原来那个失败动作的 token** 上最小化 $D_{\mathrm{KL}}(\pi_\theta(\cdot|h,a_{<t})\,\|\,\mathrm{sg}[\pi_\theta(\cdot|h,f,a_{<t})])$。
这是文献里唯一在 **AppWorld + Qwen3-4B-Instruct + LoRA** 上把 Avg@4 翻倍（9.74→18.46）的配方，
且**完全绕开"$a^\star$ 发不出来"**（因为根本不用 $a^\star$）。超参：LoRA 仅 q,v、r=32 α=64 dropout 0.05、
lr 3e-6、15 epochs、每条轨迹 ≤3 个目标步。

### P4 — 完整轮（内化 + 外化 + 2×2）

只有 P1′/P2 至少一个出信号后才做。

### 明确不做

- 不扩面板：机制没修好之前，扩面板只会增加"发不出来的动作"和"没有簇的细类"。
- **不再跑"整段 $a^\star$ + 教师 thought 一起监督"的任何变体**——这是文献里唯一被证明会掉到初始模型以下的写法。
- **不做单轮小样本 DPO**：Agentic-DPO 的 Prop 1 证明在 $\theta_0$ 处 DPO 梯度与 SFT 梯度**共线**，
  单轮 17 对 ≈ 单轮 17 条 SFT，换损失形式救不了。

---

## 5. 训练配方（文献调研已完成，详见 `raw_training_recipes.md`）

**我们观察到的现象在文献里被复现过三次，且都有量化解释：**

| 我们的观察 | 文献对应 | 数字【实测】 |
|---|---|---|
| 模仿教师写的纠正动作 → 低于未训练模型 | HINT 2606.11559 的 SD(demo) | τ-bench Retail 27.2→**22.5**、WebShop 21.8→**17.4**；作者："密集自蒸馏本身无害，害处来自上下文里有后面的动作可抄" |
| 同上 | CoT-Proxy 2611.33148（**AppWorld + Qwen3-4B + LoRA**） | 保留教师可见文本 → action-only **5.0%**，低于初始 7.3%；裁成纯动作 → **17.9%** |
| loss 被最陌生的 token 主导 | WebKD 2610.19834 的 **perplexity premium** | 学生自己 1.13 / 教师原始改写 1.90 / 教师用学生风格改写 **1.25** nats/token；premium 几乎全在 rationale token 上 |
| 86% argmax 重合 = 覆盖已经正确的部分 | JudgeMix 2611.16174（AppWorld） | 9B 上最优 **w=0**（做对的步完全不给监督），2B 上 w=0.5 |

**四条直接影响我们配方的结论：**

1. **我们的 $a^\star$ 是 `thought + ```python ... ``` `，且按 `full` 模式监督**——
   这正是 CoT-Proxy 测出来"会掉到初始模型以下"的那个配置。
   → **已实现 `--action-only`**（`msh/arms.py::_action_only`，把修复段改成 `code_only` 模式）。
   这是本轮**最便宜、最有先验**的一个改动。
2. **"让学生自己重写教师的纠正"被实测为负收益**：WebKD 的 Student Re-style Edit 28.2 **<** 域内 BC 29.4，
   而"让**教师用学生风格写**"是 **39.8**。→ 我们需要的是**教师风格化改写**（prompt 里放 K=3 条学生自己的风格范例），
   不是学生重写。这与 §3.1 的 edit-only 不冲突：edit-only 是**监督位置**的改动，风格化是**数据**的改动。
3. **域内 rehearsal 会把学习抹掉**：CoT-Proxy 把 replay 换成域内数据后，action-only 从 17.9 掉回 **7.3（= 初始）**。
   我们的 warm-start rehearsal 是**域内 CE**，方向相反——它把模型拉回 warm-start 策略，
   **这可能正是"受训状态反而更差"的一部分原因**。→ replay 应改成 **15% 域外 + KL-to-init 锚**，
   并且**所有臂用同一种 replay 形式**（否则对比被混淆）。
4. **lr 必须先扫**：4B 级 LoRA 的 lr 在文献里跨两个数量级（3e-6 ~ 5e-4），且对 lr 单调敏感直到发散。

**可直接抄的 AppWorld/Qwen3-4B 配方【实测】**：

| 来源 | LoRA | lr | passes | 其他 |
|---|---|---|---|---|
| CoT-Proxy | r=16 α=32 全 linear，dropout 0 | **3e-5** 常数，2 步 warmup，clip 1.0 | **8** | 15% **域外** replay 做 KL-to-init 锚 |
| HinT-SD | **仅 q,v**，r=32 α=64，dropout 0.05 | **3e-6** 线性，warmup 5% | 15 epochs | 4 rollouts/任务，≤3 目标步，token 级反向 KL |
| BubbleTune | q,k,v,o r=16 α=32 | 1e-4 常数 | 2 | 只对 assistant token 计 loss |

**我们现在的配方**（lr 5e-5、1 epoch、域内 CE rehearsal、整段 $a^\star$ 含教师 thought）
**恰好把文献里三条"不要这样做"全占了**。

---

## 6. 已实现的代码改动（本次提交）

| 文件 | 改动 |
|---|---|
| `msh/taxonomy.py`（新） | 9 个粗类 + 确定性关键词映射 + `coarse_counts`。实测把 22 个状态从"最大簇 2"变成"5 个 ≥3 的簇"。设计成**不需要重跑阶梯**即可重聚类已有记录 |
| `msh/preference.py`（新） | `diff_spans(chosen, rejected)`（词级 diff，返回 $a^\star$ 中真正不同的字符跨度）、`diff_stats`、`own_action`、`build_preference_pairs`（同上下文的 `(a*, a_own)` 对 + 差异跨度 + 统计） |
| `msh/arms.py` | `_action_only()` + `build_arm_dataset(action_only=)`：把修复段的监督模式改成 `code_only`，**不再监督教师的 thought 文本**（CoT-Proxy 测出这是唯一会掉到初始模型以下的配置） |
| `scripts/build_arms.py` | `--action-only` |
| `msh/profile.py` | `state_routes(kappa_metric="total", externalize_above=, n_min=)`：高 $\kappa_{\text{total}}$ 且粗类簇 ≥ n_min 的状态路由到**外化**而不是 defer |
| `scripts/train_sft.py` | `SFTDataset` 支持 `assistant_loss[].spans`：只监督指定字符跨度（edit-only SFT），`<|im_end|>` 仍被监督；未给 `spans` 时行为不变 |
| `tests/test_protocol_20261218.py` | 7 个新测试：粗类把 22 个真实标签聚成 ≥4 个可外化簇、diff 只隔离真正的编辑、偏好对共享上下文并跳过缺失轨迹、edit-only 只监督差异 token（需 torch，本机 skip）、`state_routes` 按序列级 κ 分流到外化、`_action_only` 只隔离代码块。本机 `39 passed / 4 skipped` |

---

## 7. 请回填 / 确认

1. 贪心面板的**逐任务**结果（`runs/b2/s3/panel_greedy_*/`）——现在只有汇总，
   我们需要知道哪几个受训状态在贪心下掉了。
2. 22 个状态里 **5 个 multi_step** 的迭代修复结果（`iterations` 字段）。
3. `repairs.json` 里 8 个 L4 状态的最优档是否 `verify.replay_success=False`（上轮问题，仍未答）。
4. 失败轨迹目录（`RolloutBackend(out_dir=)`）是否保留了**原始失败轨迹**——
   `build_preference_pairs` 需要它来取"学生自己在 $k^\star$ 的动作"。若没保留，
   需要用同一 seed 重跑一次面板 rollout（32 × 1 次，便宜）。
5. dev_sel 84 题的 θ0/H0 基线是否已有（`component_accept` 要用它做配对）。

---

## 8. 论文叙事（据本轮证据修订）

不要写成"MSH 让模型把修复内化，因此任务成功率上升"——**当前证据不支持，而且我们给出了不支持的机制原因**。
建议改成：

> **内化存在一个由 $\ell=-\log\pi_{\theta_0}(a^\star)$ 刻画的可行域**：$\ell$ 小的时候学生本来就会
> （内化收益小），$\ell$ 大的时候动作发不出来（内化不可能）。因此关键不是"要不要内化"，
> 而是**把每个失败状态精确地分到内化侧或外化侧**。MSH 的贡献是这条按 $\ell$ 的分流规则，
> 以及两侧各自的最优实现（内化只学差异、外化用粗类簇合成可部署组件）；
> 固定档基线把两侧混在一起，对 $\ell$ 大的状态做无效模仿、对 $\ell$ 小的状态做低收益重复。

这个叙事有实测支撑（corr = −0.415、argmax 命中 86%、32/33 首 token 分叉、5 个可外化簇），
而且它让贡献 1 与贡献 2 **互为前提**，比"三方协同进化"的笼统说法更可检验。
