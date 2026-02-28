"""Config: paths, chunk sizes, top-N, LLM. Pydantic settings from .env."""
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    data_path: str = "data"
    faiss_path: str = "faiss_index"
    chunk_size: int = 800
    chunk_overlap: int = 150
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    show_embedding_progress: bool = True
    top_k: int = 4
    openai_api_key: str = Field(default="", validation_alias="TEAMIFIED_OPENAI_API_KEY")
    openai_model: str = "gpt-3.5-turbo"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"


def get_settings() -> Settings:
    return Settings()


settings = Settings()
