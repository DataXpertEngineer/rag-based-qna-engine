"""FAISS index: build from chunks or load from disk."""
import os

from langchain_community.vectorstores import FAISS


def build_faiss_index(chunks, embeddings, faiss_path):
    """Build FAISS index from chunks, or load if a saved index exists. Uses faiss_path as the directory for the index (e.g. default 'faiss_index')."""
    os.makedirs(faiss_path, exist_ok=True)
    index_file = os.path.join(faiss_path, "index.faiss")
    if os.path.isfile(index_file):
        faiss_index = FAISS.load_local(
            faiss_path, embeddings, allow_dangerous_deserialization=True
        )
    else:
        faiss_index = FAISS.from_documents(chunks, embeddings)
        faiss_index.save_local(faiss_path)
    return faiss_index


def retrieve_top_k(faiss_index, query, k):
    """Retrieve top-k relevant chunks from FAISS index."""
    retriever = faiss_index.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)
