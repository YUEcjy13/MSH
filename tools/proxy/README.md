# 登录节点代理（只用于外网检索/下载）

目标：只让 **login01** 通过本机代理访问外网；GPU 计算节点不需要联网。

## 1. 本机

确保本机代理监听 `127.0.0.1:7897`：

```bash
curl -x http://127.0.0.1:7897 -I https://github.com
```

把 `local_ssh_config.example` 的内容合并到本机 `~/.ssh/config`，替换 HostName/User，然后：

```bash
ssh school-bigdata
```

如果 7897 冲突，把 `RemoteForward 7897 ...` 和登录节点的 `MSH_PROXY_URL` 改成 `17897`。

## 2. 登录节点验证

```bash
ss -ltn | grep 7897
bash tools/proxy/check_proxy.sh
```

## 3. 登录节点启用

```bash
source tools/proxy/proxy_on.sh
curl -I -L https://arxiv.org
```

关闭：

```bash
source tools/proxy/proxy_off.sh
```

## 4. 重要限制

- 隧道由**本机 SSH 客户端**建立；网页终端/仅登录节点无法单独建立。
- 只监听 `127.0.0.1`，GPU 计算节点不能直接使用；本方案不用于 Slurm 作业联网。
- `no_proxy` 保留教师 Ark、localhost、GitHub/Gitee/HF 镜像/阿里云直连；不要让教师 API 绕代理。
- SSH 断开后隧道消失；重新连接后重新 `source proxy_on.sh`。
- 不在项目外修改 `.bashrc` 或 `~/.ssh/config`；本目录只提供模板和登录节点开关。
