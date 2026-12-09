# syntax=docker/dockerfile:1
FROM python:3.12-slim

ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=Asia/Shanghai \
    DATA_DIR=/app/data \
    ENABLE_LOCAL_OS_NOTIFY=false

WORKDIR /app

# 先复制锁定的生产依赖清单，最大化 Docker 层缓存命中（直连国内 PyPI 镜像，零编译）
COPY requirements.docker.txt ./
RUN pip install --no-cache-dir --only-binary=:all: -i "${PIP_INDEX_URL}" -r requirements.docker.txt \
    || pip install --no-cache-dir -i "${PIP_INDEX_URL}" -r requirements.docker.txt

# 复制应用代码（data/ 与 .env 通过运行期挂载/注入，绝不打入镜像）
COPY app.py ./
COPY src ./src
COPY scripts ./scripts

RUN mkdir -p /app/data

EXPOSE 18765

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:18765/health', timeout=3)" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "18765"]
