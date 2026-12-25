# ecom-agent-demo 项目开发与运维规范

本仓库为「微信小店智能客服与商家运营 Agent」（FastAPI + LangGraph v1.x + MiniMax-M3 + 自托管 Qwen3 ONNX 嵌入模型 + 飞书 LLM-First 全能 AI 店长机器人，当前 **`v1.2.1`**）。所有针对本仓库的修改、测试与发布必须遵守以下约定：

## 1. 架构与部署拓扑（pb-server 生产环境）
- **生产主机**：局域网合盖服务器 `pb-server`（LAN `ssh pb` / `http://pb.local:18765/`；远程 Tailscale `ssh pb-remote` / `http://pb-server:18765/`）。本机 Mac 仅用于开发、测试和远程发布，不要在本机长期驻留 `uvicorn :18765` 或 `cpolar`。
- **服务分工**：
  - `ecom-agent`（`:18765`）：运行于 `pb-server` 的无头 Docker 容器（`docker-compose.yml`，容器名 `ecom-agent`，命名卷 `ecom_agent_data:/app/data` 存放 4 个 SQLite WAL 数据库避免跨 SSHFS 锁库）。
  - `embed_server`（`:18766`）：留在 `pb-server` 宿主机原生 `launchd`（`com.pangbo.ecom-embed`）运行 `Qwen3-Embedding-0.6B` ONNX INT8（512 维，`max_length=512`，离线优先），避免塞入 Docker VM 造成 8GB 内存紧张；容器通过 `http://host.lima.internal:18766/v1` 直连宿主机。
  - `cpolar`（`com.pangbo.cpolar`）：映射公网 HTTPS 至 `127.0.0.1:18765` 供微信小店安全模式回调。**严禁随意重启或停止 `com.pangbo.cpolar`**，免费版重启会导致微信回调域名变更。
  - `watchdog`（`com.pangbo.watchdog`，`scripts/pb_ops_watchdog.py`）：每 5 分钟巡检 cpolar 域名漂移（自动推飞书告警）、`:18765`/`:18766` 健康状态、每日 SQLite 在线一致性快照备份（兼容 Docker 容器快照，保留 14 天至 `backups/`）与 >5MB 日志轮转。

## 2. 安全与隐私红线
- **严禁输出或提交任何密钥**：禁止在聊天、日志、测试报告或 Git 提交中打印或泄露 `.env` 中的 `WECHAT_*`、`LLM_API_KEY`、`GEMINI_API_KEY`、`FEISHU_APP_SECRET`、`cpolar.yml` 的 `authtoken`，以及 `data/`、`backups/`、`eval/reports/` 私有数据。
- **管理台公网隔离**：`ALLOW_LAN_ADMIN=true` 仅允许无反向代理头的局域网/本机直连；携带 `X-Forwarded-*` 头的公网隧道流量必须返回 `403`；生产环境默认关闭 `/docs`、`/redoc`、`/openapi.json`（`ENABLE_API_DOCS=false`）。
- **工具沙箱与角色隔离**：
  - 所有买家工具 Schema 严禁暴露 `buyer_id` 参数，数值计算必须走 `SafeMathSandbox`；
  - 商家运营工具（`staff_*`、`check_low_stock_alerts`）与 `/api/staff/*` 接口必须严格校验 `actor_role in ("staff", "admin")` 及管理台边界守卫，买家不可通过任何意图路由或提示词注入触达；
  - 调试快照 `/api/debug/message/{msg_id}` 必须对外部输入/输出执行脱敏后再展示；
  - RAG 本地嵌入超时严格小于 `TOOL_TIMEOUT_SECONDS`（当前 `3.0s < 10.0s`），带连续 2 次失败 60s 熔断降级 BM25。

## 3. 代码、测试与 UI 约定
- **看板延迟单位**：管理台看板中的 AI 响应延迟统一使用**秒（`s`）**而非毫秒（`ms`）。
- **网络调用代理避坑**：在开发机 Mac 访问 `pb.local` / `pb-server` 或在容器/脚本访问宿主机本地端口时，必须显式关闭环境代理（`httpx.Client(trust_env=False)` / `curl --noproxy '*'`），防止 Clash 系统代理劫持局域网流量返回 `502`。
- **线上回归测试约束**：对 `pb-server` 做线上验证时，**禁止触发真实 `HUMAN_HANDOFF` / `WAITING_APPROVAL` 告警**骚扰真实飞书手机端，且必须清理所有合成测试数据。
- **每次改动发布前必跑**：
  1. 单元测试：`.venv/bin/python -m unittest discover -s tests -v`（12 个测试文件共 `71` 项单测全部通过）
  2. 离线评测：`.venv/bin/python eval/run_eval.py --mode offline`（`50/50` 全部通过）
  3. 同步 `dev` 与 `main` 分支后推送 `origin` 并更新 `pb-server` 容器。

## 4. 文档同步与本地私密文件红线
- **文档随代码同步更新（硬规范）**：每次新增功能、修改架构/API/环境变量/部署拓扑、或完成重要测试与 Badcase 修复，必须在发版或交付前同步更新对应文档（`README.md`、`ARCHITECTURE.md`、`AGENTS.md`、`docs/01`–`docs/05`），**严禁代码版本领先文档超过一个版本**。
- **本地私密文件禁入仓库**：`问题答疑大全.md`（本地个人查阅手册）与 `data/archives/`（历史归档与会话草稿）已写入 `.gitignore`，仅限本机保留，**严禁提交或推送至 GitHub**。
