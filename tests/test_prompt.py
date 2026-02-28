"""Prompt: real template. No mocks."""
import prompt


def test_prompt_has_context_and_question():
    """The RAG prompt accepts context and question and produces a string."""
    out = prompt.context_prompt.format(context="Some context here.", question="What is it?")
    assert "Some context here." in out
    assert "What is it?" in out
    assert "context" in out.lower() and "question" in out.lower()


def test_prompt_input_variables():
    """Template declares the two expected input variables."""
    assert set(prompt.context_prompt.input_variables) == {"context", "question"}
