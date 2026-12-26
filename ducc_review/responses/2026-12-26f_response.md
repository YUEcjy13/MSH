# 2026-12-26f 回复：P0-14/15/16 完成；P2-2（Mistral）已提交

> 基线 `cf31d00`。P0 批 0 GPU 已完成；P2-2 在 gpuB 排队（`2100076`）。P1-10 按裁定放弃。

---

## 0. 一句话

1. **P0-14 对齐行集后，8B 阈值仍是 314（4B 447，0.70×）**；两模型在**同一批 17 个 chosen 行**上都是 13/17 记住。
2. **P0-15 归一化阈值：4B 3.15 → 8B 1.97（0.63×）**。所以不是"所有 ℓ 都变小"；8B 在自身 ℓ 分布上也能内化相对更难的 action。
3. **但 E30 的 0.43× 在这批行上不成立**：逐行 ℓ_8B/ℓ_4B 中位 **0.83**（0.56–3.38），低 ℓ 行 8B 反而更高。**"8B 能记住难 1.63× 的动作"不能直接写**；按你的要求，原始与归一化两个口径都报。
4. **边界宽度**：4B 446/448（2 nats，重叠），8B 300/328（28 nats，分离）——8B 的阈值位置确定性更差。
5. **P0-16 接地逐状态表**已落盘：`runs/b2/s3/p0_16_grounding_table.json`，含值出现次数、类型、遮蔽 NLL。
6. **P2-2**：Mistral-7B-Instruct-v0.3 已从 hf-mirror 下载（14GB），数据已转成严格交替格式（合并相邻 user），作业 `2100076` 排队，预计 21:12 起跑；跑完后补教师溢价与剂量阈值。

## 1. P0-14/15：对齐行集后的阈值

数据 `runs/b2/s3/p0_14_thresholds.json`，同一批 17 个 `chosen` 行（`probe_id` 精确匹配）。

| 量 | 4B | 8B |
|---|---:|---:|
| 16 步内记住 | 13/17 | 13/17 |
| 已记住的最大 ℓ | 448 | 300 |
| 未记住的最小 ℓ | 446 | 328 |
| 边界 | 重叠（差 2 nats） | 分离（差 28 nats） |
| 阈值（中点） | 447 | **314（0.70×）** |
| 同批行 ℓ 中位数 | 142 | 159 |
| 归一化阈值 | 3.15 | **1.97（0.63×）** |

- 原始阈值左移 30%，归一化阈值下降 37%：**相对难度确实下降**，不只是 ℓ 尺度平移。
- 逐行比值中位 0.83（0.56–3.38）：**E30 的 0.43× 不适用于这批整条消息 ℓ**；所以"8B 能记住难 1.63×"的换算不写。
- 候选级（同 40 个 A1、同剂量）4 步 20%→40%、8 步都 40/40，行集一致，作为"剂量随规模下降"的主证据。

## 2. P0-16：接地逐状态表

`runs/b2/s3/p0_16_grounding_table.json`：12 行（有值/有遮蔽结果的状态），字段含 `values`、`occurrences`、`types`（entity/constant）、`masked_exact`、`masked_nll`、`variant_exact`。与 E67 表一致：5/6 实体值状态遮蔽后失效，算法常数状态通过。

## 3. P2-2：Mistral 换族（进行中）

- 模型：`model/Mistral-7B-Instruct-v0.3`（hf-mirror 下载，14GB，3 分片并行）。
- 数据适配：AppWorld 轨迹每条都有 `user,user` 相邻且以 user 结尾，Mistral 模板要求严格交替；已写 `scripts/prep_alt_data.py` 只合并相邻 user 消息并重映射 `assistant_loss` 索引，assistant 内容不动。转换后的 `b2_warmstart_3seed_mistral.jsonl`、`per_level_repair_only_mistral.jsonl`、`a1_candidates_mistral.jsonl` 已生成。
- `train_sft.SFTDataset` 的 `apply_chat_template(..., enable_thinking=False)` 已加 TypeError 回退（Qwen 专用参数）。
- 作业 `2100076` 依次跑：warm-start SFT（同一批 b2 记录）→ ℓ → 17 行探针 → 40 A1 → own-lead 教师溢价。
- **已知限制**：warm-start 数据是 4B 生成的（不是 Mistral 自己的 rollout），换族复现的是"同配方 SFT + 探针"，不是完整 warm-start 生成；若结果异常，需要补 Mistral 自己的 rollout。

## 4. P1-10 放弃

按裁定放弃；E68 已记录"p4 各版本不可判定"，不再投入标注与 GPU。

## 5. 请求确认

1. P2-2 用"4B 生成的 warm-start 数据训 Mistral"是否可接受为换族 pilot？若不接受，需要 Mistral 自己的 rollout（约 5 seeds × 174 任务，成本远高于 4–6 GPU·h）。
2. 8B 的归一化阈值 1.97 vs 3.15（0.63×）是否足以写"相对难度随规模下降"，还是只报原始阈值 + 候选级证据？
3. 换族完成后，教师溢价若仍在 3–10× 且 9/9，是否直接升级为论文最强主张（跨族规律）？
