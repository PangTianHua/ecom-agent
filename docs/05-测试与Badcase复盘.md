# 微信小店智能客服与商家运营 Agent · 测试体系与真实生产 Badcase 复盘

> 本文档记录系统自动化单测/集成测试覆盖范围（14 个测试文件共 **78 项单测**，含 `tests/test_v121_alert_policy.py` 与 `tests/test_v121_admin_login.py`）、50 题自动化 Eval 评测基准、真机微信小店端到端测试用例，以及从 `v0.1` 到 **`v1.2.1`** 累计沉淀的 **26+ 类真实生产 Badcase**（新增：LLM 软记忆无法约束后台定时调度器导致的提示频控失真、买家入口 Prompt 注入长推理耗时 48.8s → 确定性快拦 <0.05s）与硬化回归复盘。

---

## 1. 自动化测试与 50 题 Eval 评测体系

### 1.1 单元与集成测试（8 个测试文件 · 共 54 项全通过）
```bash
uv run python -m unittest discover -s tests -v
```

| 测试文件 | 用例数 | 核心验证范围 |
| :--- | :---: | :--- |
| `tests/test_langgraph_agent.py` | 23 | 权限矩阵、双层沙箱、长短期记忆、原生 HITL `interrupt()`/`Command(resume=...)`、卡片与多模态、零弃用警告 |
| `tests/test_local_embedding_and_lan.py` | 2 | 本地 `Qwen3` 嵌入路由优先级、超时降级与 `ALLOW_LAN_ADMIN` 鉴权隔离 |
| `tests/test_v061_hardening.py` | 6 | RAG 3s 超时与 2 次失败 60s 熔断、平滑分数融合、飞书多客户防串人、AI 恢复否定词拦截 |
| `tests/test_v062_docker_ops.py` | 2 | 看门狗容器内在线 SQLite 备份与 `.backup_source` 来源标签准确性 |
| `tests/test_v070_product_ops.py` | 5 | 全状态商品列表、上下架状态机预检、图床上传与暂存池自动清空、8 层角色隔离与 `staff_ops` 创建闭环 |
| `tests/test_v080_lifecycle_ops.py` | 6 | 广告法合规预检、沙箱按工具放宽与 `max_tokens=4096`、全生命周期改品/免审/库存流水/撤审/删品 + RAG 同步 + 主动 Webhook 事件 |
| `tests/test_v090_promo_fulfillment.py` | 5 | SKU 成本与 `MarginGuardrail` 毛利硬护栏、优惠券/限时抢购、待发货查询/发货/备注与 `OpsScheduler` 巡检去重 |
| `tests/test_v100_bi_brain.py` | 5 | 罗盘字符串分转元、资金余额、URI `?mode=ro` 只读 BI SQL 沙箱、每日经营简报与店铺健康诊断 |

### 1.2 50 题电商自动化 Eval 评测基准（`eval/`）
覆盖红线护栏、寒暄 0 工具、AST 算价快路径、售前与商品卡片、售中与订单卡片、政策 RAG、售后 HITL、多模态图片、隐私遗忘权与沙箱攻击拦截 10 大场景（最新 `v1.1.0` 离线评测 **`50 / 50 (100.0%)` 全通过**，`P50 = 3.08 ms`，`P95 = 6.14 ms`）：
```bash
# 毫秒级全量 50 题管线评测（输出 Markdown/JSON 报告至 eval/reports/）
uv run python eval/run_eval.py --mode offline

# 调用真实大模型（MiniMax-M3）端到端评测（支持 --limit N 抽样）
uv run python eval/run_eval.py --mode live --limit 15

# 将本机 data/archives/*.json 真实微信测试归档一键脱敏导出为 Eval 候选集
uv run python eval/export_archives.py
```

### 1.3 核心验证矩阵

| 测试分组 | 核心验证项 |
| :--- | :--- |
| **1. 权限与角色隔离** | 红线关键词 0-Token 秒级拦截；纯表情/打招呼 0 工具绑定；Tool Schema 严禁暴露 `buyer_id`（IDOR 防护）；`buyer` 角色彻底屏蔽 `staff_*` 商品运营工具；输出合规校验拦截提示词泄露与未付款幻觉 |
| **2. 自研双层沙箱** | `SafeMathSandbox` 精确算价与恶意注入（`__import__`、属性访问、`9**9**9` 幂运算 DoS）100% 拦截；`ToolSandbox` 超时中断、单轮配额熔断、重复参数死循环检测、60s 写操作幂等锁、手机号/门牌号/Token PII 自动脱敏与 3000 字截断 |
| **3. 长短期分层记忆** | 超过 25 轮对话保留最新上下文；`trim_messages_safely` 按完整用户回合裁剪且零孤立 `ToolMessage`；人工回复经 `aupdate_state` 同步写入 Checkpoint；长期记忆新值覆写旧值防冲突、30 天 TTL 过期、PII 拒绝入库、买家“遗忘权”即时清空 |
| **4. LangGraph 原生 HITL** | 大额退款（> ¥100）在 `hitl_approval_node` 触发原生 `interrupt()` 并持久化至 `checkpoints.db`；验证 `APPROVE` / `REJECT` / `ESCALATE` 三种 `Command(resume=...)` 精确恢复；验证进程重启仍可恢复挂起审批 |
| **5. 卡片、RAG 熔断与商品运营** | 微信 `product_share` / `order_share` 结构化提取；RAG 本地嵌入超时与熔断降级 BM25；商品上下架前置状态校验与图片暂存池自动清空 |

---

## 2. 真机微信小店端到端测试用例（6 大场景）

| 场景 | 测试输入 | 预期行为 |
| :--- | :--- | :--- |
| **1. 碎消息防抖 + 售前导购** | 2 秒内连发“在吗”+“开荒保洁多少钱” | 日志出现 `debounce_merged`，合并为 1 轮调用真实商品接口并输出纯文本报价（无 `**`） |
| **2. 结构化卡片识别** | 在微信小店转发商品卡片 / 订单卡片 | 识别为 `CardPayload`，商品卡片自动查实时 SKU 库存，订单卡片强隔离校验归属后回报状态 |
| **3. AST 算价与政策 RAG** | “买2份199保洁加60元擦玻璃减20券一共多少？支持开电子发票吗？” | 调 `calculate_order_amount` 精确算出 ¥438.00 + 调 `search_shop_policy` 准确答复发票规则 |
| **4. 长期记忆防冲突与遗忘权** | 先说“我家80平”→ 新对话说“换成120平了”→ 再说“忘掉我之前的信息” | 槽位平滑覆写为 120㎡，AI 不突兀暴露“系统记录”，最后说忘掉即清空长期记忆 |
| **5. 高危退款 HITL + 审批提示音** | Mock 模式或真实大额售后发送“帮我同意退款” | 图冻结挂起，工作台响铃 + 飞书推审批卡片，人工在网页或飞书点同意/拒绝/转人工均可闭环 |
| **6. 域外婉拒 + 红线转人工 + 开启AI** | 发“教我装 Gemini”→ 发“12315投诉”→ 人工回复 → 买家发“开启AI” | 域外礼貌简短婉拒；红线 0-Token 秒转人工；人工回复自动静音 AI；“开启AI”自助切回 |

---

## 3. 历史 22 类真实生产 Badcase 复盘与架构防线

在真实微信小店实测（累计处理数百条真实加密回调对话）中暴露并根治了以下 22 类典型线上问题：

| # | 真实生产 Badcase | 根因分析 | 已固化的架构防线 |
| :--- | :--- | :--- | :--- |
| 1 | 超过 20 条消息后 AI 失忆，反复停在最早对话 | SQL 查询写成 `ORDER BY id ASC LIMIT 20` | 改为倒序取最新 N 条再正序；LangGraph 短期记忆由 `AsyncSqliteSaver` + `trim_messages_safely` 管理 |
| 2 | 人工已接管说话，AI 仍在背后抢话 | 人工回复未自动暂停 AI 且未取消防抖队列 | `staff_reply(auto_pause_ai=True)` 自动切 `HUMAN_HANDOFF`、清防抖并同步注入 Checkpoint |
| 3 | 转人工无强提醒且买家切不回 AI | 缺乏提示音/横幅，无买家自助恢复指令 | 多端立体提醒 + 飞书长连接卡片 + 买家回复「开启AI」自助恢复 |
| 4 | 未付款订单（`status=10`）被 AI 幻觉说成“已支付可退款” | 微信原始数字状态码未标准化语义 | `WeChatShopAdapter._normalize_order()` 显式翻译 `status_text` 与 `is_paid: false` + 输出合规后置校验 |
| 5 | 4 轮工具调用后回复为空触发兜底 | 推理模型 `<think>` 吃光生成 Token 预算 | 提升生成上限 + `agent_reason` 空正文自动补发无工具纯总结 |
| 6 | 买家聊 Gemini / DeepSeek 时 AI 热情科普跑偏 | 缺少严格电商业务边界约束 | `BASE_SYSTEM_PROMPT` 硬限定电商域边界，域外礼貌 1~2 句婉拒 |
| 7 | 公网 TLS 瞬断（`SSLV3_ALERT_BAD_RECORD_MAC`）直接降级 | 单次 HTTP 请求无重试 | `invoke_llm_with_retry` 指数退避重试，重试耗尽才路由 `fallback_node` |
| 8 | 纯微信表情触发商品查询；“找店长”转人工慢 | 未做意图最小工具裁剪，红线词不全 | `chitchat` 绑定 0 工具；红线词表补齐“找店长/找老板/客服经理” 0-Token 拦截 |
| 9 | 微信聊天出现 `**星号**` 且把在售说成“在下架” | 未清洗 Markdown、未显式标注 `sale_status` | `strip_thinking_tags()` 清理 Markdown + 商品数据显式标注 `sale_status: "在售"` |
| 10 | 审批等待期买家发投诉被机械回复“正在审核” | `WAITING_APPROVAL` 分支未检查红线升级 | 审批等待期命中红线立即 `Command(resume=ESCALATE)` 释放断点并优先转人工 |
| 11 | 500 平别墅定制报价被模型自行触发转人工，或口头说“已转人工”但后台未接管 | 缺少“不擅自转人工”约束与“Fake Handoff 空口谎称转人工”后置护栏 | Prompt 明确大面积定制留在 `AI_ACTIVE`；`validate_output_compliance` 自动改写无依据“已转人工”并回写 Checkpoint |
| 12 | 公网穿透（`cpolar`）将管理台、审批与排错接口无鉴权暴露至公网 | FastAPI 路由未区分本机直连与公网隧道来源 | 新增 `require_admin_access` 依赖：本机/LAN 直连按策略放行，隧道来源默认 `403` |
| 13 | 安全模式下 Webhook 允许无 `msg_signature` 或明文绕过验签 | `if msg_signature and not verify...` 放行空签名，未拒绝安全模式明文 | 强制校验请求体 `<=1MB`、安全模式拒绝明文、密文强制校验非空 `msg_signature` 并使用 `hmac.compare_digest` |
| 14 | 审批按钮并发双击可能触发两次真实退款，且 `WAITING_APPROVAL` 期间人工发消息破坏挂起断点 | 审批前未做数据库原子抢占锁；`inject_human_message` 未跳过冻结的 interrupt 线程 | 新增 `PENDING -> PROCESSING` 原子抢占锁（`claim_approval_for_processing`）；写入前检测 `has_pending_interrupt` |
| 15 | 微信 `get_order` / `list_aftersales` 与 `MockShopAdapter` 存在 IDOR 越权隐患 | 空 `openid` 放行（Fail-Open）与通配匹配 | 微信端改为 Fail-Closed（缺失 `openid` 拒绝返回）；Mock 端严格按 `buyer_id` 精确隔离 |
| 16 | 小额退款传空 `aftersale_order_id=""` 连调绕过幂等锁；已退款单据可被重复审批 | 幂等锁基于入参而非解析后的真实 `as_id`，缺少业务终态校验 | 解析真实 `as_id` 后先校验已处理终态再加内部幂等锁；`fallback.py` 同步校验终态 |
| 17 | 单轮多次工具调用触发 `trim_messages_safely` 整轮清空历史记忆 | 朴素按尾部切片截断后丢弃了配对的 `HumanMessage` | 重写为按完整用户回合裁剪：优先压缩较早回合中间 `ToolMessage`，零孤立 `ToolMessage` |
| 18 | 空格/全角混淆红线（`改 价`/`１２３１５`）与高频差评投诉词（`黑猫`/`差评`/`报警`）绕过入口护栏 | 原正则仅做原文子串匹配，词表覆盖不足 | 入口红线新增 NFKC 归一化 + 零宽/空白/标点去噪，扩充中英文红线与越狱词表 |
| 19 | 前端工作台 `encodeURIComponent` 未转义单引号存在 Stored XSS，且 2 秒轮询全量重绘清空文本选中 | 内联 `onclick` 拼接字符串 + 无脏检查直接覆盖 `innerHTML` | 升级 `escapeHtml` 并改用 `data-*` 属性绑定；引入指纹比对跳过无变化 DOM 重绘、修复中文 IME 回车误发 |
| 20 | `SafeMathSandbox` 缺参/多参调用抛 `TypeError`；`notifier.py` AppleScript 存在引号注入 | 未校验内建函数参数个数；字符串拼接 `osascript -e` | 补齐全部函数 arity 与 `round` 小数位边界校验；改用 `osascript -e "on run argv"` 安全传参 |
| 21 | 带连字符手机号与详细门牌地址漏脱敏，且 Debug 接口原始 JSON 未脱敏 | 原正则仅匹配连续 11 位数字，`/api/debug/message/{id}` 仅脱敏 `copy_text` | 升级 `redact_pii_text` / `redact_pii_obj` 覆盖分隔符手机号与门牌号，并全量应用于 Debug JSON |
| 22 | `LocalKnowledgeRAG.search` 同步请求阻塞事件循环；429 限流缺退避重试 | 同步 `httpx.Client` 在异步工具中直接运行；未捕获 `RateLimitError` | 新增 `rag.asearch()` + SQLite WAL；LLM/Vision 接入 `429` 指数退避重试；只读工具并发 `asyncio.gather` |

---

## 4. `v0.4.0` 四路子智能体深度压测（2026-12）

使用 **4 个并行专项子智能体**（售前多轮真人压测 / 订单售后与 HITL 闭环压测 / 安全红队与对抗渗透 / 全仓库代码与架构审计）实测 90+ 真实/对抗样本并完成全量 P0/P1 修复：
- 覆盖 500 平别墅定制（零地点幻觉、零误转人工、零假转人工）、多轮面积与预约时间冲突覆盖、未付款订单（`status_code=10`）拒退、小额自动退款与大额 HITL 审批闭环、0-Token 投诉红线拦截。

---

## 5. `v0.5.0`–`v0.7.0` 回归硬化与真实发品踩坑复盘（2026-12）

1. **本地 `Qwen3` RAG 超时倒挂与 RRF 排名断层（`v0.6.1`）**：
   - 原 `LOCAL_EMBEDDING_TIMEOUT_SECONDS=15s` 大于沙箱 `10s`，导致异常时直接触发工具超时而不走 BM25 降级；收紧为 `3.0s` + `trust_env=False` + 2 次失败 60s 熔断；
   - 原 RRF 按排名融合导致零词面重叠的口语查询被撞中单字的无关文档反超；改为 `0.75×余弦 + 0.25×平滑BM25`，口语集 Top-2 召回达 **100%**。
2. **飞书长连接稳定性与防串人（`v0.6.1`）**：
   - 增加 `2s → 5s → 15s → 30s` WS 断线自动重连；多客户同时人工接管时拦截未指明目标的裸 `回复`，防止回复错买家；买家说“不要智能客服了”不再误触发「恢复 AI」。
3. **Docker 看门狗在线备份标签失真（`v0.6.2` 补丁）**：
   - 同日二次运行看门狗跳过重复备份时日志误打印 `[host]`；增加 `.backup_source` 持久化标记，准确记录 `already_backed_up[docker:ecom-agent](0)`。
4. **`MiniMax-M3` 复杂发品 Schema 适配与真实微信发品验证（`v0.7.0`）**：
   - 实测嵌套 Pydantic `$defs` 易致 M3 丢参，遂拍平为 `skus_json` / `attrs_json` 字符串并把 `head_imgs` 改由上下文自动注入；
   - 真实上传 3 张 1024×1024 棚拍图至 `mmecimage.cn` 后，M3 自主检索 `1961 数据线` 类目并填满 **12/12 属性 + 2 个 SKU**，一次成功创建并提审真实电子产品 `10002072633257`（随后已正式通过微信审核上架），暂存图片池自动清空；
   - **线上回归红线**：后续所有对 `pb-server` 的线上验证，严禁触发真实 `HUMAN_HANDOFF` / `WAITING_APPROVAL` 告警骚扰真实飞书手机端，且测试后必须清理合成状态。
