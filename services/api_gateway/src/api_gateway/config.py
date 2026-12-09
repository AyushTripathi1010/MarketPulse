"""Configuration for the api_gateway service."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """API Gateway settings — URLs of internal services we proxy to."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "local"

    # Internal service URLs — overridden via env var per environment.
    # In docker-compose these resolve via the bridge network.
    # In Lambda production they'll be the API Gateway URLs of each service.
    orchestrator_url: str = Field(default="http://orchestrator:8000", alias="ORCHESTRATOR_URL")
    forecast_url: str = Field(default="http://forecast:8000", alias="FORECAST_URL")
    backtest_url: str = Field(default="http://backtest:8000", alias="BACKTEST_URL")

    # Langfuse host — frontend's /traces page embeds this. Public-facing URL.
    langfuse_host: str = Field(default="http://localhost:3000", alias="LANGFUSE_HOST")

    # S3 bucket where the cron writes report markdown files.
    # /reports endpoint lists keys; frontend fetches them via signed URL.
    s3_bucket: str = Field(default="", alias="S3_BUCKET")
    aws_region: str = Field(default="us-east-1", alias="AWS_DEFAULT_REGION")

    # CORS — list of origins allowed to hit this API. Narrow in prod.
    # Localhost:3000 for `npm run dev`; the Vercel deploy URL gets added at
    # deploy time via the FRONTEND_ORIGIN env var.
    cors_allow_origins: list[str] = Field(
        default=["http://localhost:3000"]
    )


settings = Settings()
