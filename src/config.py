import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    port: int
    data_dir: Path
    wechat_mode: str
    wechat_app_id: str
    wechat_app_secret: str
    wechat_token: str
    wechat_encoding_aes_key: str
    debounce_seconds: float
    # 入口安全限流与管理台远程访问鉴权
    rate_limit_per_min: int
    admin_access_token: str
    allow_lan_admin: bool
    enable_api_docs: bool
    llm_provider: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    # LangGraph & 安全治理参数
    auto_refund_limit: float
    daily_token_budget: int
    tool_timeout_seconds: float
    max_tool_rounds: int
    max_tool_calls_per_turn: int
    memory_ttl_days: int
    # 人工审批与转人工通知配置（macOS 本地 + Webhook + 飞书自研应用机器人）
    enable_local_os_notify: bool
    alert_webhook_url: str
    alert_webhook_secret: str
    feishu_app_id: str
    feishu_app_secret: str
    feishu_receive_id: str
    # 多模态图片视觉识别（默认启用并复用 MiniMax-M3 主模型，也可独立指定其他 Vision 模型）
    enable_vision: bool
    vision_base_url: str
    vision_api_key: str
    vision_model: str
    # 嵌入模型配置（支持本地自托管 OpenAI 兼容 ONNX 嵌入服务 / Google Gemini 在线嵌入 / 纯 BM25）
    embedding_provider: str
    local_embedding_base_url: str
    local_embedding_api_key: str
    local_embedding_model: str
    local_embedding_dims: int
    local_embedding_timeout_seconds: float
    # Google Gemini 在线嵌入模型配置（当 EMBEDDING_PROVIDER=gemini 或未配置本地嵌入时启用）
    gemini_api_key: str
    gemini_base_url: str
    gemini_embedding_model: str
    gemini_embedding_dims: int
    gemini_proxy_url: str
    gemini_embed_daily_limit: int
    gemini_embed_rpm_limit: int
    gemini_embed_daily_char_limit: int
    # v1.2.0 商家 Boss Agent 长上下文窗口、大输出与 95% 自动/手动压缩参数
    staff_context_window_tokens: int
    staff_max_output_tokens: int
    staff_compact_threshold: float
    staff_compact_keep_recent_turns: int
    # v0.9.0+ 商家毛利底线与定时巡检/早报参数
    default_min_margin_pct: float
    enable_ops_scheduler: bool
    ops_patrol_interval_minutes: int
    unshipped_alert_hours: float
    low_stock_threshold: int
    daily_brief_hour: int

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ecom_agent.db"

    @property
    def checkpoints_db_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def memory_store_db_path(self) -> Path:
        return self.data_dir / "memory_store.db"

    @property
    def rag_vectors_db_path(self) -> Path:
        return self.data_dir / "rag_vectors.db"

    @property
    def is_wechat_live(self) -> bool:
        return (
            self.wechat_mode.lower() == "live"
            and bool(self.wechat_app_id)
            and bool(self.wechat_app_secret)
        )


def load_settings() -> Settings:
    data_dir_raw = os.getenv("DATA_DIR", "data")
    data_dir = Path(data_dir_raw)
    if not data_dir.is_absolute():
        data_dir = BASE_DIR / data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        port=int(os.getenv("PORT", "18765")),
        data_dir=data_dir,
        wechat_mode=os.getenv("WECHAT_MODE", "mock").strip().lower(),
        wechat_app_id=os.getenv("WECHAT_APP_ID", "").strip(),
        wechat_app_secret=os.getenv("WECHAT_APP_SECRET", "").strip(),
        wechat_token=os.getenv("WECHAT_TOKEN", "").strip(),
        wechat_encoding_aes_key=os.getenv("WECHAT_ENCODING_AES_KEY", "").strip(),
        debounce_seconds=float(os.getenv("DEBOUNCE_SECONDS", "2.0")),
        rate_limit_per_min=int(os.getenv("RATE_LIMIT_PER_MIN", "60")),
        admin_access_token=os.getenv("ADMIN_ACCESS_TOKEN", "").strip(),
        allow_lan_admin=_env_bool("ALLOW_LAN_ADMIN", False),
        enable_api_docs=_env_bool("ENABLE_API_DOCS", False),
        llm_provider=os.getenv("LLM_PROVIDER", "minimax").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.minimax.cn/v1").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "MiniMax-M3").strip(),
        auto_refund_limit=float(os.getenv("AUTO_REFUND_LIMIT", "100.0")),
        daily_token_budget=int(os.getenv("DAILY_TOKEN_BUDGET", "500000")),
        tool_timeout_seconds=float(os.getenv("TOOL_TIMEOUT_SECONDS", "10.0")),
        max_tool_rounds=int(os.getenv("MAX_TOOL_ROUNDS", "4")),
        max_tool_calls_per_turn=int(os.getenv("MAX_TOOL_CALLS_PER_TURN", "8")),
        memory_ttl_days=int(os.getenv("MEMORY_TTL_DAYS", "30")),
        enable_local_os_notify=_env_bool("ENABLE_LOCAL_OS_NOTIFY", True),
        alert_webhook_url=os.getenv("ALERT_WEBHOOK_URL", "").strip(),
        alert_webhook_secret=os.getenv("ALERT_WEBHOOK_SECRET", "").strip(),
        feishu_app_id=os.getenv("FEISHU_APP_ID", "").strip(),
        feishu_app_secret=os.getenv("FEISHU_APP_SECRET", "").strip(),
        feishu_receive_id=os.getenv("FEISHU_RECEIVE_ID", "").strip(),
        enable_vision=_env_bool("ENABLE_VISION", True),
        vision_base_url=os.getenv("VISION_BASE_URL", "").strip(),
        vision_api_key=os.getenv("VISION_API_KEY", "").strip(),
        vision_model=os.getenv("VISION_MODEL", "").strip(),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower(),
        local_embedding_base_url=os.getenv("LOCAL_EMBEDDING_BASE_URL", "").strip(),
        local_embedding_api_key=os.getenv("LOCAL_EMBEDDING_API_KEY", "").strip(),
        local_embedding_model=os.getenv("LOCAL_EMBEDDING_MODEL", "Qwen3-Embedding-0.6B").strip(),
        local_embedding_dims=int(os.getenv("LOCAL_EMBEDDING_DIMS", "512")),
        local_embedding_timeout_seconds=float(os.getenv("LOCAL_EMBEDDING_TIMEOUT_SECONDS", "3.0")),
        gemini_api_key=(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip(),
        gemini_base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").strip(),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2").strip(),
        gemini_embedding_dims=int(os.getenv("GEMINI_EMBEDDING_DIMS", "768")),
        gemini_proxy_url=(os.getenv("GEMINI_PROXY_URL") or "").strip(),
        gemini_embed_daily_limit=int(os.getenv("GEMINI_EMBED_DAILY_LIMIT", "800")),
        gemini_embed_rpm_limit=int(os.getenv("GEMINI_EMBED_RPM_LIMIT", "80")),
        gemini_embed_daily_char_limit=int(os.getenv("GEMINI_EMBED_DAILY_CHAR_LIMIT", "500000")),
        staff_context_window_tokens=int(os.getenv("STAFF_CONTEXT_WINDOW_TOKENS", "196608")),
        staff_max_output_tokens=int(os.getenv("STAFF_MAX_OUTPUT_TOKENS", "16384")),
        staff_compact_threshold=float(os.getenv("STAFF_COMPACT_THRESHOLD", "0.95")),
        staff_compact_keep_recent_turns=int(os.getenv("STAFF_COMPACT_KEEP_RECENT_TURNS", "6")),
        default_min_margin_pct=float(os.getenv("DEFAULT_MIN_MARGIN_PCT", "15.0")),
        enable_ops_scheduler=_env_bool("ENABLE_OPS_SCHEDULER", True),
        ops_patrol_interval_minutes=int(os.getenv("OPS_PATROL_INTERVAL_MINUTES", "60")),
        unshipped_alert_hours=float(os.getenv("UNSHIPPED_ALERT_HOURS", "24.0")),
        low_stock_threshold=int(os.getenv("LOW_STOCK_THRESHOLD", "5")),
        daily_brief_hour=int(os.getenv("DAILY_BRIEF_HOUR", "9")),
    )


settings = load_settings()
