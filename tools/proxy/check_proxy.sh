#!/bin/bash
# Read-only connectivity check. Returns 0 only if the local proxy can reach
# both GitHub and arXiv; direct mode is reported separately.
PROXY_URL="${MSH_PROXY_URL:-http://127.0.0.1:7897}"
echo "== direct (HTTP/1.1) =="
for u in https://github.com https://api.github.com https://arxiv.org; do
  printf '%-35s ' "$u"
  curl -4 --http1.1 -L -sS -o /dev/null --connect-timeout 5 --max-time 12 \
    -w '%{http_code} %{time_total}s\n' "$u" 2>&1 | tail -1
done
echo "== via $PROXY_URL =="
ok=1
for u in https://github.com https://arxiv.org https://www.google.com; do
  printf '%-35s ' "$u"
  code=$(curl -4 --http1.1 -L -sS -o /dev/null --connect-timeout 5 --max-time 15 \
    -x "$PROXY_URL" -w '%{http_code}' "$u" 2>/dev/null || true)
  echo "${code:-FAIL}"
  [ "$code" = "200" ] || ok=0
done
[ "$ok" = 1 ] && echo "PROXY READY" || echo "PROXY NOT READY (expected until RemoteForward is established)"
exit $((1-ok))
