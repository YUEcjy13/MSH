# 2026-12-31d：Step 1 **证实组级盲区（err 侧 0/16 完全失效）**；Step 2 两个底座都不过关，但**可用 stop 序列修**；xet 说明

> 基线 `4cf7a0f`。**本轮无新代码。**

## 0. 一句话

1. **Step 1 是本项目第一个干净的方法贡献**：组级 err 投影 **0/16 触发、覆盖 0/10 成功轨迹、`A_err|R=1` 保持 +1.486 不变**；轨迹级 **5/16 组、覆盖 10/10 成功轨迹、20 个错误轮全部归零**。**我上轮预测"组级看不见"，实际是 err 侧一次都没触发。**
2. **`Scale-Matched` 系数已确定**：轨迹级 `×0.875`、组级 `×0.986`。
3. **Step 2 两个底座都不过关，但原因不同**：`Qwen3-4B-Thinking` **不调工具**（0.25）；`Qwen2.5-7B-Instruct` **一次写完整条链路、连 `<tool_response>` 都自己编**（parse_fail 1.0）。
4. **⇒ 7B 的失败可以用 stop 序列修**（在 `</python_code>` 处截断）——**这是标准 agent 框架做法，不是 hack**。0.1 GPU·h 可测。
5. **xet**：HuggingFace 的新一代内容寻址存储，权重从 `cas-bridge.xethub.hf.co` 提供。**集群解析不了该域名，且 `HF_HUB_DISABLE_XET=1` 无效（服务端仍 302 到 xet-bridge）。**

## 1. Step 1：组级盲区被证实，而且是**完全失效**

| 指标 | **组级（现行）** | **轨迹级** |
|---|---:|---:|
| err 侧触发（组占比） | **0.000（0/16）** | **0.3125（5/16；10 条轨迹）** |
| **覆盖的成功轨迹** | **0/10** | **10/10** |
| rec 侧触发 | 0.250（4/16） | 0.3125（5/16；24 条轨迹） |
| 投影后 `A_err｜R=1` | **+1.486（未变）** | **0.000** |
| 投影后 `A_rec｜R=0` | −0.157 | 0.000 |
| **移除梯度质量占比** | **1.36%** | **12.54%** |

**⇒ 这比我上轮的预测强**：我以为组级是"部分失明"，实际是 **err 侧一次都没触发**。
原因就是 §3 推的那条：一组里失败占多数 ⇒ 组内 err 均值 < 0 ⇒ 投影不触发 ⇒ 成功轨迹的错误轮**完整保留 +1.486**。

**⇒ 这是论文里最有说服力的一张表**：同一批 128 条真实 rollout，两种投影作用域，**0/10 vs 10/10**。

**`Scale-Matched` 系数**：轨迹级 `×(1−0.1254)=0.875`；组级 `×(1−0.0136)=0.986`。

## 2. xet 是什么 / 为什么下不了 / 怎么办

### 2.1 xet 是什么

**Xet 是 HuggingFace 的新一代内容寻址存储（content-addressed storage）**，2025 年起逐步替代传统的 LFS/CDN。

- 权重不再从常规 CDN 提供，而是从 **`cas-bridge.xethub.hf.co`**（CAS = Content-Addressed Storage bridge）提供；
- 客户端是 Rust 写的 **`hf-xet`** 扩展，已集成进 `huggingface_hub`（≥0.30）；
- 官方退出开关是 **`HF_HUB_DISABLE_XET=1`**。

### 2.2 为什么集群下不了

集群报告：`HF_HUB_DISABLE_XET=1` **不生效（服务端仍重定向到 xet-bridge）**。

**这是关键**：该开关只让**客户端**改走传统路径，但如果**服务端对该文件只提供 Xet 存储、没有 LFS 副本**，关掉 Xet 就无处可去——小文件（config/tokenizer）能下、`model.safetensors` 不能下，正是这个特征。

**⇒ 根因是 DNS/网络：`cas-bridge.xethub.hf.co` 解析不了，不是版本问题。**

### 2.3 三个可选解法（按可靠性排序）

| # | 做法 | 可靠性 | 说明 |
|---|---|---|---|
| **1** | **用户在本机下载后上传** | **最高** | 您提的方案。**请下载 `Qwen/Qwen2.5-1.5B-Instruct`**（TACA 的参考底座，~3.1 GB，5 个文件） |
| 2 | 把 `cas-bridge.xethub.hf.co` 加进代理白名单 / 修 DNS | 中 | 若代理只放行 `huggingface.co` 而不放行 `*.xethub.hf.co`，加一条规则即可 |
| 3 | `HF_ENDPOINT=https://hf-mirror.com` | 低 | **不建议**——镜像的仓库可能过期或被改过，且我此前已两次提醒 |

**若选方案 1，请上传到共享盘**（如 `/seu_nvme/ogai/models/`），并回报 `ls -la` 与 `sha256sum`，以便核对完整性。

**⚠️ 但请先看 §3——我建议先测 stop 序列，可能根本不需要换底座。**

## 3. Step 2：两个底座都不过关，但**7B 的失败可修**

### 3.1 失败原因不同

| 底座 | `tool_call_traj_frac` | `parse_fail` | 失败方式 |
|---|---:|---:|---|
| `Qwen3-4B-Thinking-2507` @4096 | **0.25** | 0.667 | **不调工具**：4 条里 3 条第一轮就结束 |
| `Qwen2.5-7B-Instruct` | **0.0** | **1.0** | **一次写完整条链路** |

**7B 的原始输出**（关键）：
```
... you may provide rapid reasoning and then a direct <answer>.   ← 指令回声
<think> … </think>
<python_code> … </python_code>
<tool_response> 60*sqrt(2) </tool_response>   ← 模型自己编的工具返回
<answer>\boxed{62}</answer>
```

**⇒ 模型把"思考 → 调工具 → 看返回 → 作答"整条链路当成一次回答写出来，连 `<tool_response>` 都是编的。**

### 3.2 修法：stop 序列（**我强烈建议先测这个，0.1 GPU·h**）

**在 `</python_code>` 与 `</answer>` 处设 stop**：生成到第一个动作块就截断。

| 问题 | stop 序列如何解决 |
|---|---|
| 一步里两个动作开头 | **截断后只剩一个动作** |
| **编造 `<tool_response>`** | **模型没机会写到那里**；截断后由沙箱执行并回灌**真实** observation |
| 指令回声 | 回声在 `<think>` 之前，`strip_pre_think_echo` 丢弃即可 |

**⇒ 这是标准 agent 框架的做法（generate → execute → feed back），不是 hack。**

**具体规格**：
- stop sequences：`["</python_code>", "</answer>"]`
- 截断在 `</python_code>` ⇒ 执行该代码 ⇒ 把真实输出作为下一轮 observation 追加
- 截断在 `</answer>` ⇒ episode 结束，取该答案评分
- 保留 `strip_pre_think_echo`；**并新增：若首轮完全没有 `<think>` 也没有动作标签，记 `no_tag_rate`**
- **`max_new_tokens` 用 4096**（2048 的 parse_fail 更差）

**判据（冒烟，8 条）**：`tool_call_traj_frac ≥ 0.50` 且 `parse_fail_rate < 0.05`。

**若 stop 序列修好了 ⇒ 不需要下载 1.5B，用现有的 7B 即可。**

### 3.3 若 stop 序列也修不好

再走 §2.3 的方案 1（用户下载 `Qwen/Qwen2.5-1.5B-Instruct` 上传）。
**但要先说明风险**：TACA 的参考底座是 **Instruct** 系列（集群已修正我上轮"Math 系列"的表述），而 7B-Instruct 正是**不遵守单步协议**的那个——**1.5B 更可能同样不遵守**。所以 **stop 序列是更根本的修法**，换模型只是备选。

## 4. 一个 0 GPU 的重要检查（我建议加进来）

**在 MBPP+ 的 M1 数据上查：失败轨迹里有多少含 rec 轮？**

理由：MBPP+ 上 `A_rec ≥ 0` 占 97.5% ⇒ **组级** rec 投影几乎不触发。**但轨迹级 rec 截断是 $\max(\tilde A_i, 0)$——只要失败轨迹有 rec 轮就会触发。**

**⇒ 若 MBPP+ 的失败轨迹大量含 rec 轮，轨迹级投影在 MBPP+ 上就有可测量的效果**——而 MBPP+ 是我们**唯一跑通过完整 4 臂 × 3 seed 训练**的环境，成本只有 6 GPU·h/臂。

**⇒ 这可能是比换环境更便宜的一条路**（虽然 MBPP+ 的 err 侧仍无机制，但 rec 侧有）。

**请报**：M1 的 12 个 run 里，失败轨迹中含 rec 轮的比例、rec 轮总数、以及轨迹级 rec 投影会移除的梯度质量占比。

## 5. 请回复

1. **Step 2 冒烟（0.1 GPU·h，最高优先）**：加 stop 序列后重测 8 条，报 `tool_call_traj_frac` / `parse_fail_rate` / `no_tag_rate`。
2. **§4 的 MBPP+ rec 轮统计（0 GPU）**——这决定 MBPP+ 能否作为便宜的第二验证环境。
3. **是否需要用户下载 `Qwen/Qwen2.5-1.5B-Instruct`**：**先等 1 的结果**；若 stop 序列修好就不需要。
4. 确认 `Scale-Matched` 系数（轨迹级 0.875 / 组级 0.986）已写进 `birga_projection_compare.json`。

## 6. 需要 Gemini 裁决的战略问题

**我们已经烧掉四个环境**：MBPP+（无 err→rescue 机制）、SciWorld（低基线 + 语法摩擦）、BFCL（78 GPU·h/臂 + 8.6% 基线）、TACA 数学（两个底座都不过协议）。

**⇒ 请裁决**：是继续找环境，还是改变策略？

我的看法：**Step 1 的结果（0/10 vs 10/10）本身已经是一个可发表的方法贡献**——它不需要训练环境，只需要真实 rollout 数据。
**⇒ 论文的形状可能是"发现一个结构性盲区 + 给出闭式修法 + 在真实 rollout 上证明"，而不是"我们比基线高 N 个点"。**
**若如此，最小充分实验是：在 MBPP+（已跑通、6 GPU·h/臂）上跑 `vanilla` / `biGroup` / `biTraj` / `scaleMatched` 四臂 × 2 seed，验证轨迹级投影不劣于组级且优于 scale-matched。**

**关键判断**：本轮最有价值的不是又失败了一个环境，而是 **Step 1 把组级盲区钉死了——err 侧 0/16，覆盖 0/10 成功轨迹，而轨迹级 10/10**。
**这是我们第一次拥有一个"不依赖任何环境好坏"的、可复算的方法结果。**
