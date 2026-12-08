import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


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
    rate_limit_per_min: int
    llm_provider: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ecom_agent.db"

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
        llm_provider=os.getenv("LLM_PROVIDER", "minimax").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.minimaxi.com/v1").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "MiniMax-M2.5").strip(),
    )


settings = load_settings()
