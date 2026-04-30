from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    voyage_api_key: str = ""
    voyage_model: str = "voyage-3-large"

    exa_api_key: str = ""

    database_url: str = "postgresql://insightd:insightd@localhost:5433/insightd"

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    log_level: str = "INFO"

    # Free tier defaults to 0. Paid Gemini 2.5 Flash: $0.30 input / $2.50 output per 1M.
    input_token_cost_per_million: float = Field(default=0.0)
    output_token_cost_per_million: float = Field(default=0.0)


settings = Settings()
