from functools import lru_cache
from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables (or backend/.env). No secrets in code."""
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    app_env: str = 'development'
    debug: bool = False
    secret_key: str = Field(..., min_length=32, description='JWT signing key, at least 32 characters')
    database_url: str = Field(..., description='postgresql+psycopg://user:pass@host:5432/db')
    cors_origins: str = 'http://localhost:5173'
    frontend_dist: str | None = None  # when set, the API also serves the built website (single-service deploy)
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 14

    receipt_ttl_days: int = 30

    storage_provider: str = 'local'
    local_storage_path: str = 'uploads'
    max_upload_size_mb: int = 8
    max_document_size_mb: int = 15  # PDFs, Word and text files
    max_files_per_session: int = 60

    alloydb_enabled: bool = False
    alloydb_database_url: str | None = None
    vector_search_mode: str = 'auto'  # auto | embeddings | keyword

    safety_confirmation_ttl_minutes: int = 60
    auth_rate_limit_per_minute: int = 10

    @field_validator('database_url')
    @classmethod
    def _db(cls, v: str) -> str:
        v = v.strip()
        if v.startswith('postgres://'):
            v = 'postgresql+psycopg://' + v[len('postgres://'):]
        elif v.startswith('postgresql://'):
            v = 'postgresql+psycopg://' + v[len('postgresql://'):]
        if not v.startswith(('postgresql', 'sqlite')):
            raise ValueError('DATABASE_URL must be a PostgreSQL URL')
        return v

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(',') if o.strip()]

    @property
    def ai_provider(self) -> str:
        # All model inference runs in the browser through Firebase AI Logic. This server holds no model key.
        return 'firebase-ai-logic (client-side, hybrid on-device + cloud)'


@lru_cache
def get_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as e:
        missing = ', '.join(sorted({str(x['loc'][0]).upper() for x in e.errors()}))
        raise SystemExit(
            f'FixSaathi cannot start: check {missing} in backend/.env.\n'
            '  - First run? Create the file with:  python scripts/setup_env.py\n'
            '  - SECRET_KEY must be at least 32 characters; DATABASE_URL looks like postgresql+psycopg://user:pass@localhost:5432/fixsaathi'
        ) from None
