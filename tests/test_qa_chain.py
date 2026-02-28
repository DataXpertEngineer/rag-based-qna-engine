"""QA chain: real retriever and real prompt; only the LLM is a fake (no network)."""
import tempfile
from pathlib import Path

import embeddings
import qa_chain
import vectorstore
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

# Fake LLM returns fixed answers so we never call OpenAI/Ollama.
# Chain may call LLM more than once; the first response is used as the final answer.
FAKE_LLM = FakeMessagesListChatModel(
    responses=[
        AIMessage(content="The answer is forty-two."),
        AIMessage(content="What is the answer?"),
    ]
)


def test_get_chain_returns_chain():
    """get_chain returns a chain; we use a fake LLM so no real API is called."""
    emb = embeddings.get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    docs = [
        Document(page_content="The answer is forty-two.", metadata={"source": "test"}),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        faiss_path = str(Path(tmp) / "faiss")
        index = vectorstore.build_faiss_index(docs, emb, faiss_path)
        retriever = index.as_retriever(search_kwargs={"k": 1})
    chain = qa_chain.get_chain(retriever, FAKE_LLM)
    result = chain.invoke({"question": "What is the answer?", "chat_history": []})
    assert "answer" in result
    assert result["answer"] == "The answer is forty-two."
    assert "source_documents" in result
    assert len(result["source_documents"]) >= 1
