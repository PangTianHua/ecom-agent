# E-Commerce Customer Service AI Agent（微信小店智能客服 Agent）

面向真实中国电商生产场景的 **智能客服 AI Agent 系统**，已实测打通 **微信小店官方自研客服 OpenAPI（安全模式 AES-256-CBC）+ MiniMax 大模型 Function Calling + 零依赖中文 RAG + 人机协同接管与高危操作 HITL 审批工作台**。

> 详细系统设计、状态机流转、安全边界与分阶段规划见 [ARCHITECTURE.md](./ARCHITECTURE.md)。

---

## 核心特性

- **真实微信小店生产闭环（已实测零报错）**
  - 支持微信安全模式 SHA1 验签 + AES-256-CBC 加解密（[wechat_crypto.py](./src/channels/wechat_crypto.py)）
  - 使用官方 `stable_token`（异步锁缓存 + 失效自动续期），封装自研客服收发（`commkf_send_msg_to_kf` / `commkf/sendmsg`）、商品详情与 SKU 实时库存、订单状态标准化与售后查询（[wechat_shop.py](./src/channels/wechat_shop.py)）
  - 兼容多模态入站消息：文本、微信语音转文字（`voice.translated_msg`）、商品卡片（`product_share`）、订单卡片（`order_share`）
  - Webhook 5 秒内极速 ACK + `MsgId` 幂等去重 + 2 秒买家碎消息防抖聚合（[orchestrator.py](./src/orchestrator.py)）
- **多平台解耦架构（`ChannelAdapter`）**
  - 内置 `WeChatShopAdapter`（微信小店真实模式）与 `MockShopAdapter`（本地零凭证全流程演示模式），后续扩展淘宝/抖店/拼多多时 Agent 核心逻辑零改动
- **MiniMax ReAct 智能体 + 零依赖本地 RAG**
  - 基于 OpenAI 兼容协议接入 MiniMax（支持多轮 Function Calling、`<think>` 思考标签剥离、瞬时 TLS/网络错误自动退避重试与规则引擎优雅降级）
  - 内置零外部向量库依赖的中文 2-gram BM25 + Tag 知识库检索引擎（[rag.py](./src/rag.py)），首次启动自动生成可热编辑的 `data/knowledge_base.json`
- **商业级风控与人机协同（Human-in-the-Loop）**
  - **代码级硬护栏**：越权改价、Prompt 注入、投诉/12315/找店长 0 Token 秒级转人工；订单查询强制按当前买家 `openid` 隔离防越权
  - **高危写操作审批（HITL）**：单笔超过 ¥100 的退款禁止大模型直接放行，挂起审批工单由人工在工作台一键「同意/拒绝」后执行真实售后接口
  - **防抢话与强提醒双视角工作台**（[index.html](./src/static/index.html)）：人工发言自动静音 AI、买家在人工态可回复「开启AI」自助切回；工作台内置顶部警报横幅、Web Audio 提示音、标题闪烁与未读置顶红点

---

## 项目结构

```text
.
├── app.py                        # FastAPI 网关（/webhook/wechat + 双视角工作台 API + 限流）
├── pyproject.toml                # uv 项目与轻量依赖定义
├── .env.example                  # 环境变量配置模板
├── start_cpolar.sh               # 一键启动本地服务 + cpolar 中国大陆节点穿透（推荐微信小店回调）
├── start.sh                      # 一键启动本地服务 + ngrok 穿透
├── ARCHITECTURE.md               # 完整架构设计与演进路线图
└── src/
    ├── config.py                 # 配置加载（mock / live 模式与 LLM 参数）
    ├── storage.py                # 零依赖 SQLite 持久化（sessions / messages / approvals / events）
    ├── rag.py                    # 零依赖中文轻量 RAG 知识库检索引擎
    ├── agent.py                  # MiniMax ReAct 工具调用 + 代码级护栏 + 优雅降级
    ├── orchestrator.py           # MsgId 去重、2s 防抖聚合、3 态会话状态机与 HITL 编排
    ├── channels/
    │   ├── base.py               # ChannelAdapter 多平台抽象接口
    │   ├── wechat_crypto.py      # 微信安全模式 SHA1 + AES-256-CBC 加解密
    │   ├── wechat_shop.py        # 微信小店真实 OpenAPI 适配器
    │   └── mock_shop.py          # 本地模拟店铺适配器
    └── static/
        └── index.html            # 双视角工作台（Tab 1 模拟买家 + 日志 / Tab 2 人工接管与 HITL 审批）
```

---

## 快速开始（零 Docker / Redis 依赖）

### 1. 安装依赖与配置环境变量
```bash
uv sync
cp .env.example .env
```
- **本地模拟体验（默认）**：无需微信小店凭证，保持 `WECHAT_MODE=mock`，填入 MiniMax（或任意 OpenAI 兼容）`LLM_API_KEY` 即可直接体验完整 AI 客服 + HITL 审批流程。
- **对接真实微信小店**：在 `.env` 中设置 `WECHAT_MODE=live`，填入 `WECHAT_APP_ID`、`WECHAT_APP_SECRET`、`WECHAT_TOKEN`、`WECHAT_ENCODING_AES_KEY`（43 位）。

### 2. 启动服务
- 仅本地运行（访问 http://127.0.0.1:18765）：
  ```bash
  uv run uvicorn app:app --host 127.0.0.1 --port 18765
  ```
- 一键启动并穿透到公网（对接微信小店回调推荐国内节点 `cpolar`）：
  ```bash
  ./start_cpolar.sh
  # 如已配置 cpolar 固定二级子域名：
  # CPOLAR_SUBDOMAIN=your-subdomain ./start_cpolar.sh
  ```
将穿透生成的 `https://<your-domain>/webhook/wechat` 填入微信小店后台「消息推送设置」并在「客服设置」切换为「接入自研客服」，即可实现真机微信收发闭环。

---

## Roadmap
- [x] **Phase 1**：微信小店安全模式回调、多渠道抽象、SQLite 持久化、防抖/去重、状态机与双视角人工工作台
- [x] **Phase 2**：MiniMax ReAct Function Calling、零依赖中文 RAG、真实生产 Badcase 复盘修复与工作台强提醒
- [ ] **Phase 3**：日级 Token/成本预算熔断器、接口延迟与转人工率可观测看板
- [ ] **Phase 4**：50 题电商场景自动化 Eval 评测体系 + Docker Compose 云端一键部署包
