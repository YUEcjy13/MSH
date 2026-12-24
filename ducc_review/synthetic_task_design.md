# 合成任务设计（决策数 D × 格式长度 F）

> 代码已就绪并推送：`msh/synthetic.py`（生成器 + 匹配器，纯 CPU，已测）、
> `scripts/synth_emission.py`（三个 GPU 步骤的驱动）。
> 本文件说明设计理由与执行方式。

---

## 0. 为什么必须是合成任务

AppWorld 上有三个东西挡着干净的检验：

1. **长度与复杂度混淆**：500 token 的动作长是因为修复需要那么多代码，
   所以"长度"与"决策数"一起动、无法分离（E9 试过，教师根本产不出短修复）。
2. **样本被选择过**：17 个状态是"阶梯能验证出修复"的那些，
   任何比例都条件于这个选择。
3. **$\ell_{\mathcal{K}}$ 是启发式的**：AppWorld 上靠 token 分类器，
   而 E38 显示 K 占比不是常数（0.31–0.88），所以切分本身是个判断。

合成任务里 $a^\star$ 由两个**正交**因子构造，**每个字符在生成时就打上标签**，
所以决策子集是**由构造保证精确**的，不靠事后分类。

---

## 1. 设计

### 1.1 两个正交因子

| 因子 | 取值 | 含义 |
|---|---|---|
| **决策数 D** | {1, 3, 10} | API 调用个数（每个带 2 个参数） |
| **格式长度 F** | {short, long} | 注释、空行、局部变量名、守卫语句——**不改变任何 API 名/参数名/参数值** |

**正交性由构造保证**：`make_action(rng, D, "short")` 与 `make_action(rng, D, "long")`
用同一个 RNG 种子 → **完全相同的决策内容**，只是格式不同。
（测试 `test_formatting_never_changes_the_decision_content` 验证了这一点。）

### 1.2 长度范围（对齐 AppWorld 的 38–553 token）

| | short | long |
|---|---:|---:|
| D=1 | ~42 字符（≈11 token） | ~290 字符（≈72 token） |
| D=3 | ~127（≈32） | ~606（≈152） |
| D=10 | ~422（≈106） | ~1725（≈431） |

**决策字符占比**：short ~83%，long ~12–21% —— **F 确实在稀释决策 token**。

### 1.3 网格

`make_grid(n_per_cell=20)` → **6 格 × 20 = 120 个任务**（每格一个独立 RNG 流，保持可比）。

### 1.4 判据：格式不变的发射成功

```python
emission_success(emitted_code, required_calls)
```

解析出 `(api, {param: value})` 的**有序序列**并比对——**注释与空白被忽略**，
所以它对格式不变。这正是能测"F 是否影响发射"的关键。

同时报 `literal_match`（精确字符串匹配）作对照——**预期它两者都受 F 影响且低得多**，
这正好演示"字面指标被格式混淆、决策指标不被混淆"。

### 1.5 上下文刻意很短

只有 system prompt + 指令，**没有长轨迹历史** → **prefix 依赖这个混淆被彻底移除**。

---

## 2. 可 falsify 的预测（写死）

| 量 | 预测 |
|---|---|
| $\ell_{\mathcal{K}}$ | **只随 D 变**，不随 F 变 |
| $\ell$ | **两者都随** |
| 训练后 `decision_match` | **只随 D**，不随 F |
| 训练后 `literal_match` | 两者都随，且低得多 |

**若前三条成立** → "动作长度"实质是"决策数"，
我们在 AppWorld 上测到的 $\ell\approx0.6L$ 是**总体内相关而非规律**。
**若不成立** → 壁垒就是长度本身，AppWorld 的关系可以泛化。

**两种结果都能写论文**——这正是它比 E9 强的地方（E9 连一个可检验的预测都没能构造出来）。

---

## 3. 执行（三个 GPU 步骤）

```bash
# 1) 打分 + 零样本对照（一次前向/任务 + 一次生成/任务）
python -m scripts.synth_emission --model $MODEL --out runs/synth/emission \
    --n-per-cell 20 --stage score
# 产物：scores.json（逐任务 ell / ell_k / p_emit / p_emit_k）、zeroshot.json

# 2) 训练（一次 LoRA，全网格等预算——每格同样本数，不需要 padding）
python -m scripts.synth_emission --model $MODEL --out runs/synth/emission --stage train
python -m scripts.train_sft --model $MODEL --data runs/synth/emission/train.jsonl \
    --out runs/synth/emission/adapter --epochs 8 --lr 1e-4

# 3) 测训练后的发射
python -m scripts.synth_emission --model $MODEL --out runs/synth/emission \
    --stage measure --adapter runs/synth/emission/adapter
# 产物：emission.json（逐任务 decision_match / literal_match）
```

**模型**：用**基座 instruct 模型**（Qwen3-4B-Instruct-2507），**不用 $\theta_0$**——
目的是隔离发射问题，不是复现 AppWorld 数字。$\theta_0$ 可作为可选的第二轮。

**预算**：120 次前向 + 120 次生成（打分）≈ 0.5 GPU·h；
训练 120 行 × 8 epoch ≈ 1–2 GPU·h；测量 ≈ 0.5 GPU·h。**合计 ~2–3 GPU·h。**

---

## 4. 必须同时报的控制

1. **零样本 `decision_match`**（`zeroshot.json`）：每格的**起点高度**。
   若某格零样本已经很高 → 该格没有 headroom，训练测不出东西，**必须如实标注**。
2. **$\ell$ 与 $\ell_{\mathcal{K}}$ 的比值分布**：合成任务上这个比值应当**由构造可控**
   （决策字符占比已知），可与 AppWorld 的 0.31–0.88 对比。
3. **每格 20 个实例的 Wilson CI**——不要只报均值（这是小数据量纪律）。

---

## 5. 这一项能补上论文的哪三块

| 缺口 | 合成任务怎么补 |
|---|---|
| **正对照无功效**（可发射集只有 3 个，CI [0,50]） | 受控环境下可构造任意多可发射动作，**n 从 3 到几十** |
| **长度 vs 决策数不可分离** | 两个因子正交，由构造保证 |
| **$\ell_{\mathcal{K}}$ 是启发式的** | 字符级标签由构造给出，**精确** |

---

## 6. 代码结构

**`msh/synthetic.py`**（纯 CPU，已测 5 项）：
- `APIS`（12 个 mock API，**刻意不用 AppWorld 的名字**）
- `make_action(rng, D, fmt)` → `SyntheticAction`（text + `decision_spans` + `calls`）
- `make_grid(n_per_cell, d_values, f_values, seed)`
- `decision_content(code)` / `emission_success(code, required)` / `literal_match(...)`
- `token_is_decision(char_start, char_end, action)` —— **tokenizer 无关**：
  调用方传模型 token 的字符跨度，不依赖模型怎么切分

**`scripts/synth_emission.py`**：`score_actions` / `build_training_rows` / `measure_emission`

**测试**（`tests/test_protocol_20261218.py`，68 passed）：
- 格式不改变决策内容（D/F 正交性）
- `emission_success` 忽略注释空白、拒绝乱序与错值
- 决策 span 只覆盖决策内容
- `token_is_decision` 对 API 名与注释的判定
- 网格确定性与均衡性
