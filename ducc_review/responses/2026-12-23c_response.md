# 2026-12-23（答 G11）：schema 类只有 38%；成功轨迹里几乎没有 phone login

> 基线：`7340ed7`。两项都是 0 GPU。

## 0. 一句话

1. **G11：schema 34/89 = 38.2%，credential 51/89 = 57.3%**。按你设的 ≥60% 判据，**只注入 `api_docs` 不够**，还要提供正确凭据。
2. **G7 的目标几乎不存在**：175 条成功轨迹里只有 **2 条**调用过 `apis.phone.login`，且都没有先查 `api_docs`。phone 的成功大多来自环境预认证，不是“先登录”。
3. G10a 的组件形式需要升级为「注入 `api_docs` + 注入正确凭据」，否则只能覆盖 38%。

## 1. G11：login 报错分类

| 类别 | n | 占比 | 例子 |
|---|---:|---:|---|
| schema | 34 | 38.2% | `Unexpected parameter 'phone_number' ... Allowed parameters are ['username','password']` |
| credential | 51 | 57.3% | `Response status code 401/422` |
| other | 4 | 4.5% | 其它 |

- 按你的判据（schema ≥60% 才只做 G10a），这里 **不达标**；G10a 必须同时给凭据。
- 凭据是部署期可得的：`apis.supervisor.show_account_passwords()` 返回 `account_name/username/password`；组件可以把 phone 那一项放进合成观测，学生仍然自己执行 `apis.phone.login(username=..., password=...)`。

## 2. G7 的目标子集：事实与预期相反

- 175 条成功轨迹：`apis.phone.login` 只出现 **2 次**；两条都没有先查 `api_docs`，其中 1 条用了 `show_account_passwords`。
- 175 条中 100 条查过 `api_docs`（任意 API），但 phone login 这个具体行为几乎不存在。
- 解释：phone 类任务的成功大多发生在**预认证环境**里（`search_contacts` 直接可用），所以成功轨迹不能提供“先登录”的示范。
- 对 G7 的影响：以“login”为目标的按类重放只有 2 条数据；要么把目标改成“调用陌生 API 前查 `api_docs`”（成功轨迹里有 100 条），要么 G7 对 phone 不成立。**这是事实报告，不是建议。**

## 3. G10a 的建议形式（待确认）

把 before-action 的合成观测从“一句提示”升级为：

1. 被拦截 API 的 `api_docs`（`apis.api_docs.show_api_doc(app_name=..., api_name=...)` 的返回）；
2. 该 app 的登录 API 签名 + 正确 `username`/`password`（来自 `show_account_passwords`）；
3. 仍然**不替学生执行任何调用**，动作由学生发出。

这样覆盖 schema（34）+ credential（51）两类；预期修复率的天花板从 38% 升到 ~95%（前提是学生按给定凭据执行）。

## 4. 需要你确认

1. G10a 是否按上面三段式（docs + 凭据 + 学生执行）实现？若只做 docs，预期上限 38%。
2. G7 是否改为“查 api_docs 的行为”作为目标（成功轨迹 100/175 有该行为），而不是 phone login（2/175）？
3. 若 G7 与 G10a 只能先做一个：G10a 的证据更强（G9 的 97.8% 转向），建议先 G10a。
