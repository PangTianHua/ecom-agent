# 微信小店智能客服 Agent · 架构总览

> **v0.3.0 已全面升级为最新版 LangGraph v1.x 模块化架构**。本文为高层架构速览，完整细节请查阅 `docs/` 目录下的专题文档：
> - 业务闭环与微信平台规则：[docs/01-业务文档.md](./docs/01-业务文档.md)
> - 技术栈、LangGraph 核心源码与扩展指南：[docs/02-技术文档.md](./docs/02-技术文档.md)
> - 产品体验设计、安全威胁模型与记忆机制：[docs/03-设计文档.md](./docs/03-设计文档.md)
> - 部署运维与穿透避坑：[docs/04-部署与运维指南.md](./docs/04-部署与运维指南.md)
> - 自动化测试与历史 10 类 Badcase 复盘：[docs/05-测试与Badcase复盘.md](./docs/05-测试与Badcase复盘.md)

---

## 1. 整体分层架构

```mermaid
flowchart TD
    subgraph Channels["1. 外部触点与渠道层"]
        Buyer["微信小店真实买家（文本/语音/商品卡片/订单卡片）"]
        WebSim["Web 模拟买家端（支持卡片与防抖测试）"]
        Staff["人工接管 & HITL 审批工作台（三层强提醒）"]
    end

    subgraph Gateway["2. 网关与编排层 (FastAPI + SessionOrchestrator)"]
        Webhook["/webhook/wechat（AES-256-CBC 验签解密 / 5s 快速 ACK）"]
        Guard["入口防护（IP 限流 / MsgId 去重 / 2s 碎消息防抖）"]
        StateMachine["会话状态机（AI_ACTIVE / WAITING_APPROVAL / HUMAN_HANDOFF）"]
        Notifier["三层通知器（Web 差异化音色 / macOS 系统音 / Webhook）"]
    end

    subgraph LangGraphCore["3. LangGraph v1.x 认知与安全内核 (src/agent/)"]
        Graph["统一 StateGraph（context_schema + Runtime + AsyncSqliteSaver）"]
        Perm["权限策略引擎（L0-L5 / 0-Token 红线 / IDOR 强隔离）"]
        Sandbox["自研双层沙箱（ToolSandbox + SafeMathSandbox AST）"]
        Memory["长短期分层记忆（Checkpointer + SqliteMemoryStore 客观槽位）"]
        Tools["声明式 ToolRegistry（售前/订单/售后/政策/库存扩展位）"]
        HITL["原生 interrupt() + Command(resume=APPROVE/REJECT/ESCALATE)"]
    end

    subgraph Adapter["4. 电商渠道与存储层 (本地零依赖 -> 云端平滑替换)"]
        WxAPI["WeChatShopAdapter（stable_token / commkf / 商品 / 订单 / 售后）"]
        MockAPI["MockShopAdapter（离线全流程演示）"]
        RAG["LocalKnowledgeRAG（BM25 + EmbeddingProvider 扩展位）"]
        SQLite["SQLite 三库（ecom_agent.db / checkpoints.db / memory_store.db）"]
    end

    Buyer --> Webhook --> Guard --> StateMachine
    WebSim --> Guard
    Staff <--> StateMachine
    StateMachine --> Graph
    StateMachine --> Notifier
    Graph <--> Perm
    Graph <--> Sandbox
    Graph <--> Memory
    Graph <--> Tools
    Graph <--> HITL
    HITL -. "待审批强提醒" .-> Staff
    Tools --> WxAPI
    Tools --> MockAPI
    Tools --> RAG
    Graph --> SQLite
    StateMachine --> SQLite
```

---

## 2. LangGraph 统一状态图（StateGraph）

所有现有工具与未来扩展的库存管理、改地址、拦截快递、自动退款工具均通过 `ToolRegistry` 融合在同一张 `StateGraph` 中执行：

```mermaid
flowchart TD
    START(("START")) --> IG["ingress_guard\n红线硬护栏 + 遗忘权 + 日预算熔断"]
    IG -- "命中红线" --> HO["handoff_node"]
    IG -- "买家遗忘权" --> PP["post_process"]
    IG -- "预算熔断/无Key" --> FB["fallback_node"]
    IG -- "正常放行" --> ML["memory_load\n加载非过期客观槽位"]

    ML --> IR["intent_router\n卡片/意图分类 -> 最小权限工具集"]
    IR --> LLM["agent_reason\nChatOpenAICompatible(MiniMax-M3)"]

    LLM -- "异常降级" --> FB
    LLM -- "静态 L3 高危写" --> HITL["hitl_approval_node\n原生 interrupt() 冻结断点"]
    LLM -- "L0/L1/L2/L4 工具" --> TSB["sandbox_tool_gateway\nRBAC 鉴权 + 双层沙箱执行"]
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

> 可在服务运行后直接访问 `GET /api/graph/mermaid` 获取当前编译后图实例的实时 Mermaid 拓扑源码。
