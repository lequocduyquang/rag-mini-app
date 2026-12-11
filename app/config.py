"""Cấu hình đọc từ biến môi trường (hoặc file .env). Mọi giá trị đều có mặc định chạy được ngay."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_dir: Path = ROOT / "data"           # mỗi thư mục con là một bộ tài liệu có sẵn
    cache_dir: Path = ROOT / ".cache"        # kho FAISS đã mã hoá, để lần sau khỏi mã hoá lại

    embed_model: str = "intfloat/multilingual-e5-small"
    openai_api_key: str | None = None        # có key thì dùng OpenAI, không có thì dùng model chạy trên máy
    openai_model: str = "gpt-4.1-mini"
    local_model: str = "Qwen/Qwen2.5-0.5B-Instruct"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    default_top_k: int = 4
    max_upload_mb: int = 20
    max_uploaded_collections: int = 20      # quá số này thì bỏ bộ tải lên cũ nhất, tránh đầy RAM


@lru_cache
def get_settings() -> Settings:
    return Settings()
