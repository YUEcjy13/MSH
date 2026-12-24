# 2026-12-24（答 119be00）：arm8b 数据构成确认，E10′ 已提交

> 基线：`119be00`。

## 0. arm8b 的确切训练数据

`runs/b2/arms_action_only/msh/mix.jsonl`，共 **193 行**：

| 组成 | n | 标识 |
|---|---:|---|
| 成功轨迹（warm-start 5 seed） | **176** | `meta.arm` 为空 |
| 修复动作（MSH 臂） | **17** | `meta.arm == "msh"` |

- 所以 E10 记录里的“mix 含成功轨迹”是准确的；E4 记录只写了“8 遍 action-only”，没有展开成分。两处不矛盾，但 E4 的表述不完整。
- 对照臂 `replay8b` 已按“只差是否含修复动作”构造：**176 成功行 + 17 条重采样的成功行 = 193 行**（随机种子 20261224，打乱），监督行数与 arm8b 一致；token 预算会略有差异（修复动作更长），这一点会在结果里注明。

## 1. E10′ 已提交

- 训练：8B，从同一个 `warmstart_adapter_8b` 出发，8 遍、lr 1e-4、r16/α32。
- 评测：22 面板状态 × k=4，只有 `replay8b` 一个 alias（arm8b 的 rollout 复用已有 `e10.json` 结果）。
- 三个副本：`2069822`（gpuB，7/65）、`2069823`（L20）、`2069824`（A6000）；先到先跑、其余取消。
- 判据按你写死：`Δ_net = arm8b − replay8b`；若 Δ_net>0 且集中在可发射组 → 判据首次有正向预测效度；若 ≈0 → +9.09pp 全来自重放。

## 2. E9 的教师 prompt（我先给一版，你可改）

> You are fixing one step of an AppWorld agent trajectory.
> The task instruction, the agent's steps before the decision point, and the failure are below.
> Write the **shortest possible single Python API call** that repairs this step.
> Rules:
> - exactly one `apis.<app>.<function>(...)` call; no loops, no imports, no `print`, no multi-line scripts;
> - use only values already visible in the trajectory (ids, names, amounts); do not invent ids;
> - if a login/token is needed, include the single `apis.<app>.login(...)` call instead of the downstream call;
> - answer with one code block only.
>
> The goal is a call that, when spliced at this step, lets the agent finish the task.

- 验证：拼接后 1–3 次无帮助续写，`Q̂≥0.5` 才算“最短修复”；再测 ℓ 与 L。
- 若你同意这版，我按它实现 E9（2–3 GPU·h，排在 E10′ 之后）。

## 3. 14B

- 下载 + 训练 + probe 估计 >2h；按你的“不要阻塞 E10′/E9”，暂缓，等 E10′ 与 E9 结果后再决定是否值得做第三点。
