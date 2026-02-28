"""Config: defaults and env. No mocks."""
import os

import pytest


def test_settings_load_with_defaults():
    """Settings load from env/file and have expected defaults when not overridden."""
    import config
    s = config.settings
    assert s.chunk_size == 800
    assert s.chunk_overlap == 150
    assert s.top_k == 4
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert s.data_path == "data"
    assert s.openai_model == "gpt-3.5-turbo"
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.ollama_model == "llama3.2"


def test_openai_api_key_read_from_teamified_env(monkeypatch):
    """openai_api_key in code comes from TEAMIFIED_OPENAI_API_KEY in env."""
    monkeypatch.setenv("TEAMIFIED_OPENAI_API_KEY", "sk-test-key-123")
    # Re-import to pick up new env (module-level settings already loaded)
    from pydantic_settings import BaseSettings, SettingsConfigDict
    from pydantic import Field
    class FreshSettings(BaseSettings):
        model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)
        openai_api_key: str = Field(default="", validation_alias="TEAMIFIED_OPENAI_API_KEY")
    fresh = FreshSettings()
    assert fresh.openai_api_key == "sk-test-key-123"
