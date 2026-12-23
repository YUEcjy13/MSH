# 2026-12-23（答 G4b-1 裁定）：G9 结果——意图对，schema 接地错

> 基线：`8727359`。

## 0. 一句话

1. **G9：91 个拦截事件里 89 个（97.8%）在 3 步内尝试登录，但登录调用报错**；几乎都是 `phone_number` 而不是 `username`，或密码错导致 401/422。**意图对，执行接地失败。**
2. 按你的裁定删除了 `retention_drop` 二级检查；用缓存 rollout 重判，phone 组件 **accepted=true**（net 0.0、`n_hurt=0`）。但按归因记为「门通过、组件无效」，不部署、不进 G4b-2。
3. **G10（预填）是唯一能修这一类失败的形式**；G7 仍可跑，但它是内化的最后一次尝试，需你确认。

## 1. G9 四类分布

- 输入：G4b-1 的 91 个拦截事件；看拦截后 3 步内的动作。
- 产物：`runs/b2/s3/g9_after_block.json`。

| 拦截后的行为 | n | 占比 |
|---|---:|---:|
| 尝试 `apis.phone.login(...)`，调用报错 | **89** | **97.8%** |
| 登录成功但任务仍失败 | 1 | 1.1% |
| 无关动作 | 1 | 1.1% |
| 原样重试同一动作 | 0 | 0% |

- 报错样例：
  - `Unexpected parameter 'phone_number' passed to the login API ... Allowed parameters are: ['username', 'password']`
  - `Response status code 401` / `422`
- **结论**：学生知道“先登录”，但不知道 `login` 的 schema，也拿不到匹配的凭据。提示/拦截都改变不了这一点；只有 harness 替它执行登录、把 token 放进观测（预填）才能修。

## 2. retention 门的裁定与 v5c

- 已删除 `retention_drop`（CI 下界）检查，保留 hurt-count + 零假设净效应；`--retention-tolerance` 标记为 deprecated，CI 仍报告但不作门。
- 用 G4b-1 的缓存 rollout 重判：`auth_phone_safety_v5c.json`，**accepted=true**，H1 含 phone（`..._v5c_H1.json`）。
- 但按你 §1 的裁定，记为「门通过、组件无效」：触发任务 −0.9pp、修复率≈0，不部署、不跑 G4b-2。

## 3. G7 / G10

- **G10（预填执行器）**：G9 的 97.8% 正好落在你预设的“意图对、执行不了”分支，证据支持做。但它把能力放进 harness，论文主张会从“协同进化”变成“harness 进化”；需要你确认范围（只做 phone 登录预填，还是做成通用的 `login(app)` 机制）。
- **G7（按类示范重放）**：代码已有 `allocate_budget`，3 臂 × 1 seed ≈ 5.5 GPU·h。当前 GPU 队列仍紧（H100/L20/A6000 全满），需要排队；是否现在提交？
- 按“一次只跑一个”，G7 与 G10 只能先选一个。我的建议：先 G10（0 GPU 代码 + 少量 rollout 即可验证预填是否真能修 89 个事件），再决定 G7。
