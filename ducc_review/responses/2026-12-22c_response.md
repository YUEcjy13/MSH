# 2026-12-22（答 G1/G2）：首 token 翻转 0/17；auth 子类 46.2% 过门

> 基线：`da36a75`（含本侧 `e46cf62`）。G1 约 0.2 GPU·h，G2 0 GPU。

## 0. 一句话

1. **G1：反馈 KL 训练后，17 个状态的首 token argmax 一个都没翻（0/17）**，token 级命中率 87.3% → 87.4%，p_emit 量级不变。数据从 17 扩到 139 不会改变行为，除非改目标函数。
2. **G2：39 条 auth 失败中 18 条（46.2%）是“缺少登录/会话”**，通过你设的 ≥40% 门 → G4 条件成立。另外 16 条是“凭据/token 错”，前置条件检查抓不到。
3. **reach 严格变体 = 14.7%**（θ0 与 feedback 相同），签名口径 32–38% 高估约 2.2 倍。

## 1. G1：首 token 翻转率

- 数据：17 个 repaired 状态的 `@star` 记录；`theta0=warmstart_adapter_3seed` vs `feedback=feedback_kl_s100`；1×V100，8k 上下文（12k 在 32GB V100 上 OOM；head+tail 保留尾部，首 token 目标仍在）。
- 产物：`runs/b2/s3/p0flip.json`。

| 指标 | θ0 | feedback |
|---|---:|---:|
| 首 token argmax 命中目标 | 0/17 | **0/17** |
| 整段精确复现 | 0/17 | 0/17 |
| token 级 argmax 命中率（均值） | 87.3% | 87.4% |
| p_emit（log10） | −1 到 −353 | 基本不变 |

- 17/17 都是 `first_mismatch=0`，训练后仍是 0；没有“从错翻到对”，也没有“从对翻到错”，就是**完全没动**。
- 这与“KL 在 ~240 个 token 上平均、首 token 只拿 1/240 梯度”一致；也解释了为什么 33 nats 的动作级信号没有转成任务成功率。
- 建议把“首 token 翻转率”作为内化通道的正式机制指标（比 84 题 TGC 灵敏一个量级）。

## 2. G2：auth 子类

| 子类 | n | 占比 |
|---|---:|---:|
| **missing_login_or_session** | **18** | **46.2%** |
| wrong_credentials_or_token | 16 | 41.0% |
| other_auth | 5 | 12.8% |

- 产物：`runs/b2/s3/auth_subclasses.json`。
- 18 条 missing-login 是 before-action 可以表达的；16 条 wrong-credential 不能。
- 若做 G4，建议组件只覆盖“受保护 API + 历史中无登录/会话证据”，不要试图判断凭据对错。

## 3. reach 严格变体

- 前 k* 步动作序列完全一致：θ0 14.7%、feedback 14.7%；签名口径 32.4%/37.5%。
- 严格口径下，状态局部内化的可归因作用面只有约 1/7，比之前的 1/3 更小；效应量的“占比 × 修复率 × reach”估算应使用 14.7%，不是 32%。

## 4. 代码

- `eval_matrix` 的 cell 现在输出 `triggers`（`hook_counts`/`hook_fired`/`before_action` 计数），满足“0.0pp 必须能解释是否触发”。
- `track_a_decompose.py` 增加严格 reach；`scripts/auth_subclasses.py` 与 G1 的 `b2_p0flip*.slurm` 已提交。
- 协议测试 60 项通过。

## 5. 需要你定 G3/G4 的规格

1. **G3（V2 目标函数探针，~3 GPU·h）**：是否按你 §3.2 的“带反馈生成动作 → 去掉反馈做 CE 蒸馏”，在 139 条上训练 1 seed，以“首 token 翻转 ≥30% 且动作质量 ≥60%”为门？G1 的 0/17 说明这个门是必要的。
2. **G4（auth before-action，~6 GPU·h）**：是否现在做？组件范围建议只覆盖 18 条 missing-login 对应的受保护 API；需要你确认 `require_present` 的证据形式（如 `access_token`/`login` 在历史中出现）以及是否用 `--extra-seeds`。
3. **Track B 的 25 GPU·h**：在首 token 0/17 的前提下，是否先只做 G3、不投完整 Track B？
