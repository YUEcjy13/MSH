#!/bin/bash
# Source this file on the login node after the local SSH RemoteForward is up:
#   source tools/proxy/proxy_on.sh
# It does not create the SSH tunnel; the tunnel must be established by your
# local SSH client (RemoteForward 7897 127.0.0.1:7897).
PROXY_URL="${MSH_PROXY_URL:-http://127.0.0.1:7897}"
if ! curl -x "$PROXY_URL" -sS -I --connect-timeout 5 --max-time 10 \
      https://github.com >/dev/null 2>&1; then
  echo "ERROR: proxy $PROXY_URL is not reachable from this login node." >&2
  echo "Check: ss -ltn | grep 7897; then run the local SSH RemoteForward." >&2
  return 1 2>/dev/null || exit 1
fi
export http_proxy="$PROXY_URL"
export https_proxy="$PROXY_URL"
export HTTP_PROXY="$PROXY_URL"
export HTTPS_PROXY="$PROXY_URL"
export ALL_PROXY="$PROXY_URL"
export all_proxy="$PROXY_URL"
# Keep local services, the teacher API, and already-direct mirrors off the proxy.
export no_proxy="localhost,127.0.0.1,::1,.volces.com,ark.cn-beijing.volces.com,github.com,api.github.com,raw.githubusercontent.com,codeload.github.com,gitee.com,hf-mirror.com,mirrors.aliyun.com"
export NO_PROXY="$no_proxy"
# msh.llm reads MSH_PROXY; empty means direct for the teacher API.
export MSH_PROXY=""
echo "proxy on: $PROXY_URL"
echo "direct: github/gitee/hf-mirror/aliyun; proxied: arxiv/search/paper sites"
