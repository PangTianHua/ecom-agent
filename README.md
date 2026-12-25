# E-Commerce Customer Service & Merchant Ops AI Agent（微信小店智能客服与商家运营 Agent）

面向真实中国电商生产场景的 **LangGraph v1.x 智能客服与商家运营 AI Agent 系统**（当前版本 **`v1.2.1`**），已实测打通 **微信小店官方自研 OpenAPI（AES-256-CBC 安全模式 + 商品全生命周期 + 审核失败诊断整改闭环 + 优惠券/抢购营销 + 订单履约 + 电商罗盘/资金 BI）+ LangGraph 显式状态图编排 + MiniMax-M3 多模态与 Tool Calling 容错 + 8 层角色隔离与双层沙箱 + 本地 `Qwen3-Embedding-0.6B` ONNX 混合检索 + 飞书 LLM-First 全能 AI 店长（原生富文本/Card 2.0 表格渲染 + RAG 长期记忆 + 95% 自动/手动压缩 + 告警策略硬控制） + 6 视图模块化 Web 工作台（浅/深色自适应） + `pb-server` 无头 Docker 混合部署**。

---

## 文档导航（完整中文文档体系）

| 文档 | 内容定位 |
| :--- | :--- |
| [ARCHITECTURE.md](./ARCHITECTURE.md) | `v1.2.1` 系统分层架构、混合部署视图与统一状态图总览 |
| [AGENTS.md](./AGENTS.md) | 生产运维拓扑、安全隐私红线、测试基线与文档同步规范 |
| [docs/01-业务文档.md](./docs/01-业务文档.md) | 买家客服闭环、家政预约、商家全链路运营（发品/毛利/营销/履约/BI）与主动事件推送 SOP |
| [docs/02-技术文档.md](./docs/02-技术文档.md) | LangGraph v1.x 零弃用实现、核心模块源码解析、`Qwen3 ONNX + Gemini + BM25` RAG、飞书长连接、5 库/表结构与 75 条 API 契约 |
| [docs/03-设计文档.md](./docs/03-设计文档.md) | 6 视图工作台与飞书体验设计、8 层角色隔离与威胁模型、长期记忆防冲突与演进路径 |
| [docs/04-部署与运维指南.md](./docs/04-部署与运维指南.md) | 本机开发启动、全量环境变量表、微信/飞书后台配置、宿主机 ONNX 嵌入服务、Docker 混合部署与看门狗运维 |
| [docs/05-测试与Badcase复盘.md](./docs/05-测试与Badcase复盘.md) | 75 项单测与 50 题 Eval 基准、真机 6 大场景用例、历史 22 类 Badcase 与 `v0.5.0`–`v1.2.1` 回归复盘 |

---

## 核心特性（`v1.2.1`）

- **LangGraph v1.x 统一状态图编排（零弃用 API）**
  - 采用 `StateGraph(EcomGraphState, context_schema=BuyerRuntimeContext)` + `Runtime[T]` 上下文注入与 `AsyncSqliteSaver` 持久化 Checkpointer（[graph.py](./src/agent/graph.py)），支持 `/api/graph/mermaid` 实时导出图拓扑。
  - 声明式 `ToolRegistry` 插件扩展中心（[src/agent/tools/](./src/agent/tools/)），已注册 **46 个工具（43 个启用 + 3 个预留禁用扩展位）**，统一覆盖买家客服与商家全链路运营。
- **8 层角色隔离与自研双层安全沙箱**
  - **L0–L5 权限引擎**（[permissions.py](./src/agent/permissions.py)）：入口 0-Token 红线硬护栏（NFKC + 零宽字符清洗）、按角色与意图最小权限裁剪、买家端工具严格隐藏 `buyer_id` 防 IDOR；`staff_*` 商品运营工具仅对 `staff/admin` 可见，公网隧道访问管理台接口强制 `403`。
  - **自研双层沙箱**（[sandbox.py](./src/agent/sandbox.py)）：`ToolSandbox`（参数清洗、超时隔离、配额与死循环拦截、写操作 60s 幂等锁、只读工具并发 `asyncio.gather`、输出 PII 脱敏）+ `SafeMathSandbox`（AST 白名单算术求值器）。
- **本地 `Qwen3-Embedding-0.6B` ONNX + Gemini + BM25 三级混合 RAG**
  - [rag.py](./src/rag.py) 支持 `EMBEDDING_PROVIDER=auto` 自动路由：优先调用宿主机 `:18766` 的 `Qwen3-Embedding-0.6B` ONNX INT8（512 维，`3s` 超时 + 2 次失败 60s 熔断），其次可选 Google `gemini-embedding-2`（带 RPD/RPM/字符三层防烧卡熔断），异常时零延迟无感退化为纯 BM25，采用 `0.75×余弦 + 0.25×平滑BM25` 融合打分并持久化向量缓存（`data/rag_vectors.db`）。
- **飞书 LLM-First 全能 AI 店长 Agent（`v1.2.0`–`v1.2.1`）+ 6 视图模块化 Web 工作台（`v1.1.0`）**
  - **告警策略硬控制（`v1.2.1`）**：新增 `staff_manage_alert_policy` 工具与 `GET/POST /api/staff/ops/alert-policy`，将后台定时巡检冷却小时数、仅紧急履约预警模式、每日早报开关与跨午夜免打扰时段持久化至 `kv_settings`，由 `OpsScheduler` 运行时硬生效执行（共 **62 个活跃工具**）。
  - 基于 `lark-oapi` WebSocket 长连接（[feishu_bot.py](./src/feishu_bot.py)），免公网回调、断线指数退避重连：支持手机端一键审批退款（`interrupt()` + `Command(resume=...)`）、引用卡片双向回复微信买家（多客户防串人拦截），以及管理员私聊发图上传微信 CDN 并用自然语言驱动 AI 发品与上下架。
  - Web 管理台（[index.html](./src/static/index.html) + `src/static/{css,js}/`，所有静态资源受 `require_admin_access` 与 `HttpOnly` Cookie 保护）采用左侧可折叠导航 + 浅/深色自适应主题 + 原生 `<dialog>` 弹窗，提供 **6 大视图**：人工接管与审批 / 模拟买家沙盒 / 商品与审核中心（含审核失败一键诊断与巡检静音） / 订单履约与营销（待发货/优惠券/秒杀/SKU成本） / 在线知识库 RAG / 运营看板与 BI 大脑（延迟统一按秒展示，含只读 BI SQL 探索器）。
- **商家全链路运营闭环 + BI 经营大脑（`v0.8.0` → `v1.0.2`）**
  - **飞书预警一键闭环处理（`v1.0.2`）**：飞书巡检/审核预警卡片落库 `feishu_ops_alerts`，支持引用或自然语言指代（“把这些警告全部解决”）自动注入预警上下文；飞书运营指令改为非阻塞异步执行（4s 进度提示 + 180s 超时 + 商家角色 20 次工具配额），并支持 `staff_manage_patrol_mute` 静音/恢复巡检预警。
  - **商品审核失败感知 → 诊断 → 整改闭环（`v1.0.1`）**：完整解析微信 `ProductSpuAudit.audit_info`（`busi_audit_info` 字段级驳回原因）持久化入 `product_audit_records`，巡检主动发现 `edit_status=3` 失败商品，融合 `getproductrestrictedinfo`/`categoryprecheck`/`category/classify` 与无品牌商标/3C 充电头合规检测（[audit_diagnoser.py](./src/agent/audit_diagnoser.py)），支持一键诊断与 `staff_update_product` 改稿重提。
  - **商品全生命周期与合规（`v0.8.0`）**：全状态商品查询、上架/下架、免审改价改库存（`auditfree`）、深合并全量改品（`product/update`）、撤回审核/删除、SKU 库存流水、`ProductComplianceChecker` 广告法/站外引流预检、商品变更自动同步客服 RAG、以及微信审核/异常下架/纠纷/售后事件秒推飞书。
  - **毛利护栏、营销与履约巡检（`v0.9.0`）**：`sku_costs` 成本台账 + `MarginGuardrail` 最低毛利硬护栏（拦截亏本改价/发券/秒杀）；优惠券 CRUD 与限时抢购；待发货订单查询、快递/虚拟发货（`delivery/send`）、商家备注（`merchantnotes/update`）；`OpsScheduler` 定时巡检超时未发货与低库存（6 小时去重）。
  - **电商罗盘 BI 大脑与只读 SQL（`v1.0.0`）**：接入微信罗盘 T+1（店铺概览/热销榜/单品）与资金余额流水（`funds/getbalance` / `getfundsflowlist`），支持每日早报（`build_daily_ops_brief`）、高退款/低转化/毛利/缺货只读诊断（`diagnose_store_health`）及 URI `?mode=ro` 只读 BI SQL 沙箱（[bi_sql.py](./src/agent/bi_sql.py)）。

---

## 项目结构

```text
.
├── app.py                          # FastAPI 网关（lifespan + /webhook/wechat + 75 条管理台/知识库/商品/营销/履约/BI API）
├── Dockerfile                      # ecom-agent 生产容器镜像（锁定 requirements.docker.txt）
├── docker-compose.yml              # Docker Compose 编排（ecom_agent_data 命名卷 + host.lima.internal 宿主机互通）
├── pyproject.toml                  # uv 依赖定义（langgraph 1.x + langchain 1.x + lark-oapi + FastAPI）
├── requirements.docker.txt         # Docker 构建锁定依赖清单
├── AGENTS.md                       # 项目开发、pb-server 运维与文档同步规范
├── ARCHITECTURE.md                 # 架构速览与状态图总览
├── .env.example                    # 环境变量配置模板
├── start_cpolar.sh / start.sh      # 本机调试穿透启动脚本
├── docs/                           # 完整中文多文档体系（01–05）
├── services/
│   └── embed_server/server.py      # 宿主机原生 ONNX Runtime Qwen3-Embedding-0.6B 微服务（:18766）
├── scripts/
│   └── pb_ops_watchdog.py          # 5 分钟运维看门狗（cpolar 漂移告警 + 容器内在线 SQLite 备份 + 日志轮转）
├── tests/
│   ├── test_langgraph_agent.py     # 权限/沙箱/记忆/原生HITL/卡片/多模态核心测试（23 项）
│   ├── test_local_embedding_and_lan.py # 本地嵌入服务路由与 LAN 鉴权测试（2 项）
│   ├── test_v061_hardening.py      # RAG 熔断/飞书防串人/AI恢复硬化测试（6 项）
│   ├── test_v062_docker_ops.py     # 看门狗容器备份与日志标签测试（2 项）
│   ├── test_v070_product_ops.py    # 商品上下架/图片暂存/角色隔离/AI发品测试（5 项）
│   ├── test_v080_lifecycle_ops.py  # 全生命周期改品/合规护栏/RAG同步/主动Webhook事件测试（6 项）
│   ├── test_v090_promo_fulfillment.py # 毛利底线/优惠券/限时抢购/发货履约/巡检测试（5 项）
│   └── test_v100_bi_brain.py       # 罗盘BI/资金余额/只读SQL沙箱/早报/店铺诊断测试（5 项）
├── eval/
│   ├── dataset_50.json             # 50 题电商全场景自动化 Eval 评测集
│   ├── run_eval.py                 # offline / live 评测运行器（输出通过率与 P50/P95 延迟）
│   └── export_archives.py          # 将本机 data/archives/ 归档脱敏导出为 Eval 候选样本
└── src/
    ├── config.py                   # 全量配置加载（渠道/LLM/风控/飞书/视觉/本地与Gemini嵌入）
    ├── storage.py                  # SQLite 业务库（sessions/messages/approvals/bookings/kv_settings/feishu_msg_links）
    ├── notifier.py                 # 四通道审批与转人工通知器（Web + macOS + Webhook + 飞书）
    ├── feishu_bot.py               # 飞书自研应用 WS 机器人（审批、双向代聊、发图存CDN、AI商品运营）
    ├── rag.py                      # Qwen3 ONNX + Gemini + BM25 三级混合检索与向量缓存（rag_vectors.db）
    ├── orchestrator.py             # 去重、2s 防抖、状态机、HITL 恢复与 staff_ops 图片暂存编排
    ├── ops_scheduler.py            # 超时未发货/低库存定时巡检与每日早报调度器
    ├── agent/                      # LangGraph v1.x 核心模块包
    │   ├── state.py                # EcomGraphState / BuyerRuntimeContext / CardPayload
    │   ├── llm.py                  # ChatOpenAICompatible（MiniMax-M3 适配、畸形工具修复、429 重试）
    │   ├── multimodal.py           # 多模态视觉识别（复用 MiniMax-M3 或独立 Vision API）
    │   ├── permissions.py          # L0-L5 权限策略引擎、红线硬护栏与合规检测
    │   ├── compliance.py           # 广告法/站外引流/医疗违禁词前置确定性合规质检器
    │   ├── margin_guard.py         # SKU 成本与最低毛利率硬护栏（拦截亏本改价/发券/秒杀）
    │   ├── product_kb_sync.py      # 商品上下架/改价/改库存自动同步客服 RAG 知识库
    │   ├── bi_sql.py               # URI ?mode=ro 只读 BI SQL 安全沙箱
    │   ├── bi_brain.py             # 每日经营早报聚合与店铺只读健康诊断引擎
    │   ├── sandbox.py              # ToolSandbox + SafeMathSandbox（AST 白名单）+ PII 脱敏
    │   ├── memory.py               # SqliteMemoryStore（长期客观槽位）+ 回合级安全裁剪器
    │   ├── fallback.py             # 确定性规则降级引擎
    │   ├── graph.py                # LangGraph StateGraph 组装与 AsyncSqliteSaver 生命周期
    │   └── tools/                  # 声明式工具域（共 46 个工具：43 启用 + 3 禁用扩展位）
    ├── channels/                   # ChannelAdapter 多平台解耦层（WeChatShopAdapter + MockShopAdapter）
    └── static/                     # 6 视图模块化 Web 工作台（index.html + css/* + js/*）
```

---

## 快速开始

### 方式一：本机开发启动

```bash
uv sync
cp .env.example .env
uv run uvicorn app:app --host 127.0.0.1 --port 18765
```
浏览器访问 http://127.0.0.1:18765 即可体验 6 视图工作台。运行全部自动化校验：
```bash
uv run python -m unittest discover -s tests -v
uv run python eval/run_eval.py --mode offline
```

### 方式二：Docker Compose 生产混合部署（`pb-server`）

```bash
docker compose up -d --build
docker compose ps
```
> 完整环境变量、宿主机 `embed_server (:18766)` 拉起、`cpolar` 穿透、飞书配置与 `pb_ops_watchdog.py` 容器内在线备份步骤，请查阅 [docs/04-部署与运维指南.md](./docs/04-部署与运维指南.md)。

---

## Roadmap
- [x] **Phase 1–2（`v0.1`–`v0.2`）**：微信小店安全模式回调、多渠道抽象、SQLite 持久化、防抖/去重、状态机、MiniMax ReAct 与中文 RAG
- [x] **Phase 3（`v0.3.0`–`v0.4.0`）**：LangGraph v1.x 重构、L0–L5 权限与双层沙箱、分层记忆、原生 `interrupt()` HITL、50 题 Eval、四路子智能体压测加固与公网 403 隔离
- [x] **Phase 4（`v0.5.0`–`v0.6.2`）**：在线知识库 CRUD 与 Badcase 晋升 Eval 飞轮、飞书 WS 长连接双向代聊、自托管 `Qwen3-Embedding-0.6B` ONNX 混合检索、无头 Docker 混合部署与看门狗自动备份
- [x] **Phase 5（`v0.7.0`）**：商家商品上下架、微信永久图床 CDN 上传、8 层角色隔离与 `MiniMax-M3` 多轮自然语言发品闭环
- [ ] **Phase 6（规划中）**：接入微信 `/channels/ec/product/update` 支持修改已有商品（先拉全量再增量 Merge）、分批次图片池与批量建品/上架、暴露自定义运费模板与售后地址参数
