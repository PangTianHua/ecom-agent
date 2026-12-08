# E-Commerce Customer Service AI Agent（微信小店智能客服 Agent）

面向真实中国电商生产场景的 **LangGraph v1.x 智能客服 AI Agent 系统**，已实测打通 **微信小店官方自研客服 OpenAPI（安全模式 AES-256-CBC）+ LangGraph 显式状态图编排 + MiniMax 推理模型 Function Calling + 代码级权限引擎与自研双层沙箱 + 长短期分层记忆 + 原生 `interrupt()` HITL 审批与三层强提醒工作台**。

---

## 文档导航（完整中文文档体系）

| 文档 | 内容定位 |
| :--- | :--- |
| [ARCHITECTURE.md](./ARCHITECTURE.md) | 架构速览与核心状态图总览 |
| [docs/01-业务文档.md](./docs/01-业务文档.md) | 电商客服整体闭环、售前/售中/售后/卡片 SOP、微信小店真实平台规则与人机协同规范 |
| [docs/02-技术文档.md](./docs/02-技术文档.md) | LangGraph v1.x 零弃用实现、六大模块源码解析、新增工具扩展指南、SQLite 表结构、API 契约与 Gemini Embedding RAG 演进路线 |
| [docs/03-设计文档.md](./docs/03-设计文档.md) | 产品体验设计（买家无恐慌感、后台安全与效率平衡）+ 系统威胁模型、长期记忆防冲突与云端演进设计 |
| [docs/04-部署与运维指南.md](./docs/04-部署与运维指南.md) | 本机零依赖启动、`cpolar` 国内穿透与代理避坑、微信安全模式配置、环境变量与归档运维 |
| [docs/05-测试与Badcase复盘.md](./docs/05-测试与Badcase复盘.md) | 自动化单测/集成测试矩阵、真机 6 大场景用例与历史 10 类真实生产 Badcase 复盘 |

---

## 核心特性（v0.3.0 · LangGraph v1.x 重构版）

- **LangGraph v1.x 统一状态图编排（零弃用 API）**
  - 采用 `StateGraph(EcomGraphState, context_schema=BuyerRuntimeContext)` + `Runtime[T]` 上下文注入与 `AsyncSqliteSaver` 持久化 Checkpointer（[graph.py](./src/agent/graph.py)），支持 `/api/graph/mermaid` 实时导出图拓扑
  - 声明式 `ToolRegistry` 插件扩展中心（[src/agent/tools/](./src/agent/tools/)），提前预留库存管理（`staff` 专属）、改地址、拦截快递、补发换货等扩展槽位，新增工具自动融入统一状态图
- **代码级权限引擎与自研双层安全沙箱**
  - **L0–L5 六级权限矩阵**（[permissions.py](./src/agent/permissions.py)）：入口 0-Token 红线硬护栏、按意图最小权限裁剪（纯表情 0 工具）、订单/售后 Tool Schema 绝不暴露 `buyer_id`（防 IDOR 越权）
  - **自研双层沙箱**（[sandbox.py](./src/agent/sandbox.py)）：`ToolSandbox`（参数清洗、超时隔离、配额与死循环熔断、写操作 60s 幂等锁、输出截断与 PII 脱敏）+ `SafeMathSandbox`（纯 AST 白名单算术求值器，防金额心算错误与注入 DoS）
- **防冲突、反刻板印象、无隐私恐慌的分层记忆**
  - 短期记忆由 `AsyncSqliteSaver` 按 `thread_id = buyer_id:e{epoch}` 隔离，配合 `Tool-Pair-Safe` 安全窗口裁剪与人工发言同步注入
  - 长期记忆（[memory.py](./src/agent/memory.py)）只存客观业务槽位（Upsert 覆写防冲突 + 30 天 TTL + 高敏 PII 拦截 + 买家遗忘权），工作台透明可视化增删改
- **原生 Human-in-the-Loop（`interrupt()` + `Command(resume=...)`）与三层强提醒**
  - 单笔超额退款在 `hitl_approval_node` 原生挂起并持久化至 SQLite（进程重启仍可恢复）；工作台一键支持「同意执行 / 拒绝 / 转人工沟通」三种决议
  - 三层提醒：网页差异化提示音（审批三连和弦 + 30s 温和复响）与桌面弹窗 + macOS 本机系统音/横幅兜底（[notifier.py](./src/notifier.py)）+ 外部 Webhook 扩展位
- **真实微信小店生产闭环与结构化卡片识别**
  - 兼容文本、微信语音转文字、**商品卡片**（自动查实时 SKU 库存）与**订单卡片**（强隔离查订单状态与物流），支持 AES-256-CBC 安全模式、5 秒极速 ACK、`MsgId` 去重与 2 秒防抖聚合

---

## 项目结构

```text
.
├── app.py                          # FastAPI 网关（lifespan + /webhook/wechat + 工作台/记忆/图拓扑 API）
├── pyproject.toml                  # uv 依赖定义（langgraph 1.x + langchain 1.x + FastAPI + SQLite）
├── .env.example                    # 环境变量配置模板
├── start_cpolar.sh                 # 一键启动本地服务 + cpolar 国内节点穿透
├── start.sh                        # 一键启动本地服务 + ngrok 穿透
├── ARCHITECTURE.md                 # 架构速览与状态图总览
├── docs/                           # 完整中文多文档体系
│   ├── 01-业务文档.md
│   ├── 02-技术文档.md
│   ├── 03-设计文档.md
│   ├── 04-部署与运维指南.md
│   └── 05-测试与Badcase复盘.md
├── tests/
│   └── test_langgraph_agent.py     # 权限/沙箱/记忆/原生HITL/卡片/多模态全量自动化测试
├── eval/
│   ├── dataset_50.json             # 50 题电商全场景自动化 Eval 评测集
│   ├── run_eval.py                 # offline / live 评测运行器（输出通过率、P50/P95 延迟报告）
│   └── export_archives.py          # 将本机 data/archives/ 归档脱敏导出为 Eval 候选样本
└── src/
    ├── config.py                   # 配置加载（渠道/LLM/风控阈值/预算/通知）
    ├── storage.py                  # SQLite 业务存储（sessions/messages/approvals/events/daily_usage）
    ├── notifier.py                 # 人工审批与转人工后端通知器（macOS 系统音 + Webhook）
    ├── rag.py                      # 轻量 BM25 RAG + EmbeddingProvider 扩展位
    ├── orchestrator.py             # MsgId 去重、2s 防抖、3 态状态机与 LangGraph HITL 编排
    ├── agent/                      # LangGraph v1.x 核心模块包
    │   ├── state.py                # EcomGraphState / BuyerRuntimeContext / CardPayload
    │   ├── llm.py                  # ChatOpenAICompatible（MiniMax/DeepSeek/Qwen 适配与重试）
    │   ├── multimodal.py           # 可插拔图片多模态视觉识别（支持 Vision API + 优雅降级）
    │   ├── permissions.py          # L0-L5 权限策略引擎、红线硬护栏与输出合规校验
    │   ├── sandbox.py              # ToolSandbox + SafeMathSandbox（AST 白名单）+ PII 脱敏
    │   ├── memory.py               # SqliteMemoryStore（长期客观槽位）+ Tool-Pair-Safe 裁剪器
    │   ├── fallback.py             # 确定性规则降级引擎
    │   ├── graph.py                # LangGraph StateGraph 组装与 AsyncSqliteSaver 生命周期
    │   └── tools/                  # 声明式插件化工具域（含未来库存/改地址/补发扩展位）
    │       ├── registry.py
    │       ├── presales.py
    │       ├── orders.py
    │       ├── aftersale.py
    │       ├── inventory.py
    │       ├── policy.py
    │       └── handoff.py
    ├── channels/                   # ChannelAdapter 多平台解耦适配层
    │   ├── base.py
    │   ├── wechat_crypto.py
    │   ├── wechat_shop.py
    │   └── mock_shop.py
    └── static/
        └── index.html              # 双视角智能工作台（卡片模拟/审批三按钮/长期记忆/图轨迹）
```

---

## 快速开始（零 Docker / Redis 依赖）

```bash
uv sync
cp .env.example .env
uv run uvicorn app:app --host 127.0.0.1 --port 18765
```
打开浏览器访问 http://127.0.0.1:18765 即可体验双视角工作台；运行自动化测试：
```bash
uv run python -m unittest discover -s tests -v
```
详细对接真实微信小店与 `cpolar` 穿透步骤请见 [docs/04-部署与运维指南.md](./docs/04-部署与运维指南.md)。

---

## Roadmap
- [x] **Phase 1**：微信小店安全模式回调、多渠道抽象、SQLite 持久化、防抖/去重、状态机与双视角工作台
- [x] **Phase 2**：MiniMax ReAct Function Calling、零依赖中文 RAG、10 类真实生产 Badcase 复盘修复、归档清空与客户备注
- [x] **Phase 3（v0.3.0）**：LangGraph v1.x 全面重构、L0–L5 权限策略引擎、自研双层沙箱、防冲突分层记忆、原生 `interrupt()`/`Command(resume=...)` HITL、日级 Token 熔断、三层强提醒、多模态图片通道、50 题自动化 Eval 基准与完整中文文档体系
- [ ] **Phase 4**：接入 Google Gemini `gemini-embedding-2` Hybrid RRF RAG + Docker Compose 云端一键部署包
