import os
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # HF Space — remote GPU inference
    HF_SPACE: str = os.getenv("HF_SPACE", "yisol/IDM-VTON")
    HF_TOKEN: str | None = os.getenv("HF_TOKEN", None)

    # Local inference fallback (unused when HF Space is set)
    MODEL_ID: str = os.getenv("MODEL_ID", "yisol/IDM-VTON")
    DEVICE: str = os.getenv("DEVICE", "cpu")
    MIXED_PRECISION: str = os.getenv("MIXED_PRECISION", "no")

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = int(os.getenv("PORT", "8000"))
    BASE_URL: str = os.getenv("BASE_URL", "http://localhost:8000")
    ALLOWED_ORIGINS: list[str] = ["*"]

    # Rate limiting
    RATE_LIMIT_RPM: int = int(os.getenv("RATE_LIMIT_RPM", "20"))

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
