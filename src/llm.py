"""Chat model for answers: OpenAI if API key set, else Ollama."""
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

import config


def get_llm():
    """Return the LLM instance. Uses OpenAI when api_key is set, otherwise Ollama."""
    api_key = (config.settings.openai_api_key or "").strip()
    if api_key:
        return ChatOpenAI(
            temperature=0,
            model=config.settings.openai_model,
            api_key=api_key or None,
        )
    base_url = config.settings.ollama_base_url.rstrip("/").replace("/v1", "")
    return ChatOllama(
        temperature=0,
        model=config.settings.ollama_model,
        base_url=base_url,
    )
