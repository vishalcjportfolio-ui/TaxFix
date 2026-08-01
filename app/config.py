from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./gst_admin.db"
    cors_origins: str = "http://localhost:5173"

    # ---- LLM back-end (agents call app.llm, never a vendor SDK directly) ----
    # provider: "anthropic" (hosted Claude) | "openai" (Ollama/vLLM serving Hermes)
    llm_provider: str = "anthropic"
    llm_model: str = "claude-opus-4-8"
    anthropic_api_key: str = ""
    # For provider="openai": an OpenAI-compatible endpoint. Ollama default below.
    openai_base_url: str = "http://localhost:11434/v1"
    openai_api_key: str = ""  # Ollama ignores this; vLLM/gateways may need it.

    # ---- Always-on agent scheduler ----
    agent_loop_enabled: bool = True
    agent_loop_interval_seconds: int = 120  # detection + agent review cadence

    # ---- Learned ML detection layer (classifier + anomaly) ----
    # Off by default: even with trained models on disk, the engine emits only the
    # deterministic rule findings until this is turned on. Flip to true in .env
    # once the persisted models have been reviewed. See app/detection/ml_layer.py.
    ml_layer_enabled: bool = False

    # ---- Buyer-side bridge (TaxFix user app -> enforcement) ----
    # The admin pulls buyer-confirmed fake-invoice signals from the user app each
    # cycle. Empty base_url disables the bridge.
    user_app_base_url: str = "http://127.0.0.1:5000"

    # Auth — override in .env for anything real
    secret_key: str = "dev-insecure-change-me"
    admin_username: str = "admin"
    admin_password: str = "admin123"
    token_ttl_hours: int = 12

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
