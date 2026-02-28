"""Embeddings via sentence-transformers (e.g. all-MiniLM-L6-v2)."""
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str, show_progress_bar: bool = True):
        self._model = SentenceTransformer(model_name)
        self._show_progress_bar = show_progress_bar

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts_clean = [t.replace("\n", " ") for t in texts]
        return self._model.encode(texts_clean, show_progress_bar=self._show_progress_bar).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode(text.replace("\n", " ")).tolist()


def get_embeddings(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    show_progress_bar: bool = True,
):
    return SentenceTransformerEmbeddings(model_name, show_progress_bar=show_progress_bar)
