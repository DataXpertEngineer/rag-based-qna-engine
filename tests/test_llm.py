"""LLM: mock only config.settings so we don't call real OpenAI/Ollama."""
from unittest.mock import MagicMock, patch

import pytest


def test_get_llm_returns_ollama_when_no_api_key():
    """When TEAMIFIED_OPENAI_API_KEY is empty, we get an Ollama client."""
    with patch("llm.config.settings") as mock_settings:
        mock_settings.openai_api_key = ""
        mock_settings.openai_model = "gpt-3.5-turbo"
        mock_settings.ollama_base_url = "http://localhost:11434"
        mock_settings.ollama_model = "llama3.2"
        import llm
        model = llm.get_llm()
    assert model is not None
    assert "Ollama" in type(model).__name__


def test_get_llm_returns_openai_when_api_key_set():
    """When TEAMIFIED_OPENAI_API_KEY is set, we get an OpenAI client."""
    with patch("llm.config.settings") as mock_settings:
        mock_settings.openai_api_key = "sk-fake-key"
        mock_settings.openai_model = "gpt-3.5-turbo"
        mock_settings.ollama_base_url = "http://localhost:11434"
        mock_settings.ollama_model = "llama3.2"
        import llm
        model = llm.get_llm()
    assert model is not None
    assert "OpenAI" in type(model).__name__
