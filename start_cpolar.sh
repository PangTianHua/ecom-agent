#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-18765}"
CPOLAR_REGION="${CPOLAR_REGION:-cn_top}"
CPOLAR_SUBDOMAIN="${CPOLAR_SUBDOMAIN:-}"

cleanup() {
  echo ""
  echo "正在关闭本地服务与 cpolar..."
  kill "${UVICORN_PID:-}" "${CPOLAR_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "1/2 启动 FastAPI 服务 (http://127.0.0.1:${PORT})..."
uv run uvicorn app:app --host 127.0.0.1 --port "${PORT}" &
UVICORN_PID=$!

sleep 1

SUBDOMAIN_ARGS=()
if [[ -n "${CPOLAR_SUBDOMAIN}" ]]; then
  SUBDOMAIN_ARGS=(-subdomain="${CPOLAR_SUBDOMAIN}")
fi

echo "2/2 启动 cpolar 中国大陆节点穿透 (region=${CPOLAR_REGION}${CPOLAR_SUBDOMAIN:+, subdomain=${CPOLAR_SUBDOMAIN}})..."
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  cpolar http -region="${CPOLAR_REGION}" "${SUBDOMAIN_ARGS[@]}" -inspect-addr=127.0.0.1:4042 -log=stdout -log-level=info "${PORT}" &
CPOLAR_PID=$!

echo ""
echo "=================================================="
echo "本机访问地址: http://127.0.0.1:${PORT}"
echo "cpolar 抓包台: http://127.0.0.1:4042"
echo "请在上方日志中查看 Tunnel established at https://... 地址"
echo "按 Ctrl+C 可同时停止两个服务"
echo "=================================================="

wait
