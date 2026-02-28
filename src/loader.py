"""Load and chunk PDF(s)."""
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_chunk_pdf(data_path, chunk_size, chunk_overlap):
    """Load PDF and split into chunks."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    if path.is_file():
        documents = PyMuPDFLoader(str(path)).load()
    else:
        loader = DirectoryLoader(
            str(path), glob="**/*.pdf", loader_cls=PyMuPDFLoader, recursive=True
        )
        documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    return chunks
