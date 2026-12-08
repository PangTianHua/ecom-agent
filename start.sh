#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-18765}"
NGROK_DOMAIN="${NGROK_DOMAIN:-}"

cleanup() {
  echo ""
  echo "正在关闭本地服务与 ngrok..."
  kill "${UVICORN_PID:-}" "${NGROK_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "1/2 启动 FastAPI 服务 (http://127.0.0.1:${PORT})..."
uv run uvicorn app:app --host 127.0.0.1 --port "${PORT}" &
UVICORN_PID=$!

sleep 1

if [[ -n "${NGROK_DOMAIN}" ]]; then
  echo "2/2 启动 ngrok 固定域名穿透 (https://${NGROK_DOMAIN})..."
  ngrok http --url="${NGROK_DOMAIN}" "${PORT}" --log=stdout &
else
  echo "2/2 启动 ngrok 随机域名穿透..."
  ngrok http "${PORT}" --log=stdout &
fi
NGROK_PID=$!

echo ""
echo "=================================================="
echo "本机访问地址: http://127.0.0.1:${PORT}"
echo "ngrok 抓包台: http://127.0.0.1:4040"
echo "按 Ctrl+C 可同时停止两个服务"
echo "=================================================="

wait
