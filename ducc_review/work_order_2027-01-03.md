# 2027-01-03（执行 Gemini v8.1 · 五臂开跑前）：**tacaAP 的作用范围修正成立**；但训练器缺一个必需字段

> 基线 `ecdebb4`。**本轮无新代码**（补丁由集群落地）。
> v8.1 的裁定我全部同意，**其中"作用范围"那条我核实成立——我上一轮的修复确实不完整。**

## 0. 一句话

1. **【核实成立】Gemini 补的 `tacaAP` 作用范围偏差是真的**：我核了 `TACA.pdf` §4.1 Eq.(6)——$\mathcal{Z}$ 是"**组内所有轨迹中构成工具调用的 token**"，**不只是 `err` 轮**。**我上一轮只改了符号（`err` → `up`），范围没改，不完整。**
2. **【阻塞】训练器缺一个必需字段**：`birga_advantage.apply_arm` 期望 `r["turns"] = [{"role","ntok","adv"}]`，**但 `math_probe.py` 只落盘 episode 级 `s["roles"]`（list）/ `s["tool_calls"]`（count）/ `s["adv"]`——没有 per-turn `ntok`。⇒ `apply_arm` 在当前数据上跑不起来。**
3. **【精确规格】`tacaAP` 应在 token-span 级实现**（TACA 原文是 "tokens forming tool calls"），turn 级是简化，需写明偏离。
4. **【小修正】TACA Figure 2 的 x 轴是 0–500 步**，"100–200 步"是 Gemini 的近似读数；**定性结论（60 步属早期）成立**。
5. 采纳：option (b)（五臂 = 模块 2 消融）、weak 灰区放行、真实 tokenizer、`--dump-diagnostics` 并入 smoke、step-60 checkpoint 存档。

---

## 1. 核实：Gemini 的"作用范围"修正成立

**`TACA.pdf` §4.1 Eq.(6) 原文**：

> "For each prompt $x$, let $\mathcal{Z}$ denote the model-generated tokens **forming tool calls across its sampled trajectories**, and let $A_i$ denote the GRPO advantage of trajectory $i$. We compute the mean advantage over these tokens and the corresponding correction:
> $$\bar{A}_{x,\mathcal{Z}}=\frac{1}{|\mathcal{Z}|}\sum_{(i,h,t)\in\mathcal{Z}}A_i,\qquad b_{x,\mathcal{Z}}=\max\{-\bar{A}_{x,\mathcal{Z}},\,0\}$$
> where $(i,h,t)$ indexes the trajectory, turn, and **token position**, and $|\mathcal{Z}|$ is the number of **tool-call tokens** in the set. Advantage Projection replaces $A_i$ with $A_i+b_{x,\mathcal{Z}}$ **exclusively at positions in $\mathcal{Z}$**."

**⇒ 三点**：
1. **符号**：$b=\max\{-\bar A,0\}$ ⇒ **均值为负时上移**（目标 $\bar A'\ge0$）。**我抓对了。**
2. **范围**：$\mathcal{Z}$ = **全部工具调用 token**（含成功的工具轮、err 轮、rec 轮），**不只是 err 轮**。**我漏了，Gemini 抓对。**
3. **粒度**：索引到 **token position** ⇒ **token-span 级才忠实**；turn 级是简化。

**⇒ 我上一轮的 `_shift(grp, "err", "up")` 只覆盖 err 轮，不是忠实的 TACA-AP。**

---

## 2. 【阻塞】训练器缺 per-turn `ntok`

**`birga_advantage.py` 期望的结构**：

```python
def _role_mass(turns, role):
    return [t["ntok"] for t in turns if t["role"] == role]      # 需要 per-turn ntok
def _group_role_mean(group, role):
    tot = sum(t["ntok"] for r in group for t in r["turns"] if t["role"] == role)
    acc = sum(t["adv"] * t["ntok"] for r in group for t in r["turns"] if t["role"] == role)
```

**`math_probe.py` 实际落盘的**（`state` 每条）：
```python
{"task","memory","actions","turns":0,"done","tool_calls":0,"tool_errors":0,"parse_fail":0,
 "roles":[...],          # ← per-turn 角色列表（有）
 "adv": ...,             # ← episode 级优势
 ...}
```

**⇒ 有 per-turn 角色（`roles` 列表），但没有 per-turn `ntok`，也没有 per-turn `adv`（只有 episode 级）。**
**⇒ `apply_arm` 需要 `r["turns"] = [{"role","ntok","adv"}, ...]`，当前数据跑不起来。**

**⇒ 训练器必须先构造 per-turn 记录**，至少含：

| 字段 | 来源 | 用途 |
|---|---|---|
| `role` | 复用 `s["roles"]` | err / rec / norm |
| `ntok` | **新增**：该轮 completion 的 token 数 | 所有加权均值（token-mean 口径） |
| `adv` | 由 `apply_arm` 填 | — |
| **`has_tool_call`** | **新增**：该轮是否含 `<python_code>` | **`tacaAP` 的 $\mathcal{Z}$** |
| （可选）`tool_span` | **新增**：`<python_code>…</python_code>` 的 token 起止 | **token-span 级 TACA** |

**⚠️ `ntok` 必须与 loss 的 token 口径一致**（只计 completion、不计 prompt/observation），否则加权均值与实际梯度不一致。

---

## 3. `tacaAP` 的精确实现规格

```python
def taca_advantage_projection(group):
    """TACA §4.1 Eq.(6)：把组内所有工具调用 token 的均值抬到 >= 0。
    忠实版本是 token-span 级；turn 级是简化，需在论文里写明。"""
    # Z = 组内所有轨迹、所有轮次中"构成工具调用的 token"
    Z = [t for r in group for t in r["turns"] if t["has_tool_call"]]
    if not Z:
        return 0.0
    tot = sum(t["ntok_tool"] for t in Z)          # 工具调用 token 数（span 级）
    mean = sum(t["adv"] * t["ntok_tool"] for t in Z) / tot
    b = max(-mean, 0.0)                            # 均值为负时上移
    for t in Z:
        t["adv_tool"] += b                         # 只加在 Z 的位置上
    return b
```

**两条实现选项**（请集群选一个并写进 `experiment_results.md`）：

| 选项 | $\mathcal{Z}$ 的定义 | 忠实度 | 复杂度 |
|---|---|---|---|
| **A（推荐）** | `<python_code>…</python_code>` 的 **token span** | **忠实于 Eq.(6)** | 需记录 span 的 token 起止 |
| **B（简化）** | 含 `<python_code>` 的**整轮**所有 token | 偏离（把同轮的 `<thought>` 也算进去了） | 只需 `has_tool_call` |

**⇒ 我推荐 A**（TACA 明确索引到 token position）；若时间紧用 B，**必须在论文里写明"我们用 turn 级近似了 TACA 的 token-span 级投影"**。

**必补单测**（Gemini 已要求，我补齐）：
1. 构造组级工具 token 均值 $<0$ 的输入 ⇒ 断言 `tacaAP` 把它**精确上移到 `0.0`**；
2. 断言**非工具轮（纯作答轮）的 `adv` 不被平移**；
3. 断言组级工具均值 $\ge0$ 时 **$b=0$、什么都不改**（TACA 保留正信用）；
4. 断言**轨迹间的优势差 $A_i-A_j$ 在工具 token 上保持不变**（TACA 原文："the uniform offset preserves the advantage difference"）。

---

## 4. 对 Figure 2 说法的小修正

Gemini 写"TACA Figure 2 明确显示…主要发生在 **100–200 步之后**"。

**我核了 caption**：*"Figure 2: Training dynamics of MT-GRPO. (a) Validation accuracy **peaks and then falls below the non-agentic reference**. (b) Tool-execution success declines despite broadly stable tool-use rates."*
**x 轴是 0–500 步。** caption 没给峰值位置。

**⇒ "100–200 步"是近似读数，不可引用为原文数字。** 但**定性结论成立**：曲线是"先升后跌"、跨度 500 步 ⇒ **60 步确实属早期**。
**⇒ 论文里请写"MT-GRPO 的验证准确率在 500 步内先升后跌破非 agentic 参照"，不要写具体步数。**

---

## 5. 采纳的其余裁定

| 项 | 采纳 |
|---|---|
| **Q2 = option (b)**：五臂 = 模块 2（投影）的严格消融，模块 1 留待 E1 | **同意**。控制变量最干净（`scaleMatched` 与 `biTraj` 的唯一差异就是"精准角色截断 vs 均匀缩放"）。**但论文必须把主张限定为"模块 2 的消融"，不能声称完整 Bi-RGA 有效——模块 1 未测。** |
| **Q3 = weak 档，灰区放行** | **同意**，理由已写入 `experiment_results.md` |
| Q4 真实 tokenizer 计数 | 同意 |
| Q5 `--dump-diagnostics` 并入 1-step smoke | 同意 |
| Q6 每步落盘 `removed_grad_mass` / `gamma_t` / 五臂 `grad_norm` | 同意 |
| **step-60 保存完整 checkpoint**（含 LoRA + 优化器状态） | **同意，这条很关键**——若要续训到 150–200 步，没有优化器状态会断掉动量 |
| 训练器配置（我 §6 那份） | 同意（`lr=1e-6`、T=1.0/top-p=1.0、每 batch 1 policy epoch、3s 超时、5 轮、16×G8、LoRA r16/α32、`kl_coef=0.0`、token-mean） |

---

## 6. 执行顺序

| 序 | 任务 | 预算 | 门控 |
|---|---|---|---|
| **1** | **补 per-turn 记录**（`ntok` / `has_tool_call` / `tool_span`）**+ 修 `tacaAP`（符号 + 范围）+ 4 个单测** | 0 GPU | 4 个单测全过；**断言非工具轮不被平移** |
| **2** | `feedback_tokens_per_ep` 改真实 tokenizer | 0 GPU | — |
| **3** | **1-step Trainer Smoke** | ~0.1 GPU·h | `loss` / `grad_norm` 有限；`gamma_t` 落盘；**dump 1 条完整 prompt** |
| **4** | **Weak 档五臂 60 步（seed=0）** | ~31.5–36 GPU·h | **保存 step-60 完整 checkpoint（含优化器状态）**；每 15 步评 MATH-500 |
| **5（并行）** | E1 强档设计 | 0 GPU | 不阻塞主线 |

**⚠️ 第 1 步是硬阻塞**：没有 per-turn `ntok`，`apply_arm` 跑不起来；`tacaAP` 不改范围，就不是 TACA。

---

## 7. 请集群回复

1. **第 1 步（0 GPU）**：per-turn 记录补齐 + `tacaAP` 双修 + **4 个单测通过**（尤其"非工具轮不被平移"与"轨迹间优势差保持不变"）。
2. **`tacaAP` 选的是 span 级（A）还是 turn 级（B）**——**必须写进 `experiment_results.md`**。
3. **1-step smoke**：`loss`/`grad_norm`/`gamma_t` + 1 条完整 prompt。
4. 五臂 60 步结果 + step-60 checkpoint 是否已存。

**关键判断**：v8.1 的两条裁定我核实都成立，**其中"作用范围"那条补上了我漏掉的一处——TACA 的 $\mathcal{Z}$ 是全部工具调用 token，不只是 err 轮。**

**但还有一个比符号更基础的阻塞：`apply_arm` 需要 per-turn `ntok`，而当前 rollout 记录里没有。**
**⇒ 这条不补齐，五臂一行都跑不起来。**
