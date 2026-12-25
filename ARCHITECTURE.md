# 微信小店智能客服与商家运营 Agent · 架构总览

> **当前版本 `v1.2.1`（LangGraph v1.x 模块化 + 飞书 LLM-First 全能 AI 店长 + 告警策略硬控制 + 6 视图 Web 工作台 + `pb-server` Docker 混合部署架构）**。本文为高层架构速览，完整细节请查阅 `docs/` 目录下的专题文档：
> - 业务闭环、运营 SOP 与微信平台规则：[docs/01-业务文档.md](./docs/01-业务文档.md)
> - 技术栈、LangGraph 核心源码、RAG、飞书桥与 API 契约：[docs/02-技术文档.md](./docs/02-技术文档.md)
> - 产品体验设计、8 层角色隔离与安全威胁模型：[docs/03-设计文档.md](./docs/03-设计文档.md)
> - 部署运维、宿主机 ONNX 服务与 Docker 看门狗：[docs/04-部署与运维指南.md](./docs/04-部署与运维指南.md)
> - 自动化测试矩阵与真实 Badcase 复盘：[docs/05-测试与Badcase复盘.md](./docs/05-测试与Badcase复盘.md)

---

## 1. 整体分层与混合部署架构

```mermaid
flowchart TD
    subgraph Channels["1. 外部触点与双端入口"]
        Buyer["微信小店真实买家（文本/语音/商品卡片/订单卡片/图片）"]
        WebSim["Web 6 视图工作台（接管审批 / 沙盒 / 商品审核 / 订单营销 / KB / 看板BI）"]
        Feishu["飞书自研应用机器人（WS 长连接：手机审批 / 双向代聊 / 发图上架）"]
    end

    subgraph Gateway["2. 网关与编排层 (Docker: ecom-agent :18765)"]
        Webhook["/webhook/wechat（AES-256-CBC 验签解密 / 5s 快速 ACK）"]
        Guard["入口防护（公网管理接口 403 隔离 / IP 限流 / MsgId 去重 / 2s 防抖）"]
        StateMachine["会话与运营编排（AI_ACTIVE / WAITING_APPROVAL / HUMAN_HANDOFF + staff_ops 图片池）"]
        Notifier["四通道通知器（Web 音频 / macOS 系统音 / Webhook / 飞书卡片）"]
    end

    subgraph LangGraphCore["3. LangGraph v1.x 认知与安全内核 (src/agent/)"]
        Graph["统一 StateGraph（context_schema + Runtime + AsyncSqliteSaver）"]
        Perm["8 层角色隔离与权限引擎（L0-L5 / 0-Token 红线 / IDOR 隔离 / staff 专属）"]
        Sandbox["自研双层沙箱（ToolSandbox 只读并发 + SafeMathSandbox AST）"]
        Memory["长短期分层记忆（Checkpointer + SqliteMemoryStore 客观槽位）"]
        Tools["声明式 ToolRegistry（44 工具：41 启用 [含 32 个运营/BI工具] + 3 禁用扩展位）"]
        HITL["原生 interrupt() + Command(resume=APPROVE/REJECT/ESCALATE)"]
    end

    subgraph Adapter["4. 渠道适配、宿主机推理与持久化存储"]
        WxAPI["WeChatShopAdapter（客服 / 订单 / 售后 / 上下架 / 类目 / CDN 图床 / 发品）"]
        MockAPI["MockShopAdapter（离线全流程演示与单测）"]
        RAG["三级混合 RAG（0.75×向量 + 0.25×平滑BM25，2次失败60s熔断）"]
        EmbedHost["宿主机原生 embed_server :18766（Qwen3-Embedding-0.6B ONNX INT8，512维）"]
        SQLite["SQLite 四库（Docker 命名卷 ecom_agent_data：业务/断点/记忆/向量缓存）"]
    end

    Buyer --> Webhook --> Guard --> StateMachine
    WebSim --> Guard
    Feishu <--> StateMachine
    StateMachine --> Graph
    StateMachine --> Notifier
    Graph <--> Perm
    Graph <--> Sandbox
    Graph <--> Memory
    Graph <--> Tools
    Graph <--> HITL
    HITL -. "待审批强提醒" .-> Feishu
    Tools --> WxAPI
    Tools --> MockAPI
    Tools --> RAG
    RAG -- "host.lima.internal:18766" --> EmbedHost
    Graph --> SQLite
    StateMachine --> SQLite
```

---

## 2. LangGraph 统一状态图（StateGraph）

所有买家客服工具与商家商品运营工具均通过 `ToolRegistry` 融合在同一张 `StateGraph` 中执行，依靠服务端注入的 `BuyerRuntimeContext.actor_role` 实现物理级分流：

```mermaid
flowchart TD
    START(("START")) --> IG["ingress_guard\n(buyer: 红线护栏+遗忘权 | staff: 跳过直行) + 日预算熔断"]
    IG -- "命中红线" --> HO["handoff_node"]
    IG -- "买家遗忘权" --> PP["post_process"]
    IG -- "预算熔断/无Key" --> FB["fallback_node"]
    IG -- "正常放行" --> ML["memory_load\n加载非过期客观槽位"]

    ML --> IR["intent_router\n(buyer -> 客服/算价 | staff -> merchant_ops) -> 最小权限工具集"]
    IR --> LLM["agent_reason\nChatOpenAICompatible(MiniMax-M3, 畸形调用修复+<think>清洗)"]

    LLM -- "异常降级" --> FB
    LLM -- "静态 L3 高危写" --> HITL["hitl_approval_node\n原生 interrupt() 冻结断点"]
    LLM -- "L0/L1/L2/L4 工具" --> TSB["sandbox_tool_gateway\nRBAC 鉴权 + 只读并发/写操作顺序沙箱"]
    LLM -- "最终文本回复" --> PP

    TSB -- "动态升档 L3" --> HITL
    TSB -- "转人工控制" --> HO
    TSB -- "ToolMessage 回填" --> LLM

    HITL -. "Command(resume=APPROVE/REJECT/ESCALATE)" .-> HITL
    HITL -- "ESCALATE" --> HO
    HITL -- "APPROVE/REJECT" --> PP

    FB -- "降级态命中大额退款" --> HITL
    FB -- "普通降级" --> PP

    HO --> MS["memory_save\n异步沉淀客观非PII槽位"]
    PP --> MS
    MS --> END(("END"))
```

- **双角色物理分流**：
  - `actor_role="buyer"`：线程为 `{buyer_id}:e{epoch}`，仅能路由到 `presales` / `calc` / `order` / `aftersale` / `chitchat` / `handoff`，工具白名单彻底屏蔽所有 `ToolDomain.INVENTORY` 运营工具。
  - `actor_role="staff"`：线程隔离为 `staff_ops:{staff_id}:e{epoch}`，跳过买家红线护栏直接进入 `merchant_ops` 分支，绑定 8 个启用的商品/类目/库存运营工具，缺项时通过 `AsyncSqliteSaver` 多轮对话续接追问。
- **实时拓扑查看**：服务运行后访问 `GET /api/graph/mermaid`（受管理台权限守卫保护）可导出当前编译后图实例的实时 Mermaid 拓扑源码。
