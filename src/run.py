import os

from config import settings
import embeddings
import loader
import llm
import qa_chain
import vectorstore


def main():
    print("Loading and chunking PDF...")
    try:
        chunks = loader.load_and_chunk_pdf(settings.data_path, settings.chunk_size, settings.chunk_overlap)
    except FileNotFoundError as e:
        print("Error:", e)
        return
    if not chunks:
        print("No PDF content found. Add PDFs to the data path and try again.")
        return

    print("Creating embeddings...")
    emb = embeddings.get_embeddings(
        settings.embedding_model,
        show_progress_bar=getattr(settings, "show_embedding_progress", True),
    )

    print("Building or loading FAISS index...")
    faiss_index = vectorstore.build_faiss_index(chunks, emb, settings.faiss_path)

    retriever = faiss_index.as_retriever(search_kwargs={"k": settings.top_k})
    model = llm.get_llm()
    chain = qa_chain.get_chain(retriever, model)

    chat_history = []
    while True:
        question = input("\nAsk a question (or type 'exit'): ").strip()
        if not question:
            continue
        if question.lower() == "exit":
            break
        result = chain.invoke({"question": question, "chat_history": chat_history})
        answer = result["answer"]
        chat_history.append((question, answer))

        print("\nUser Query:", question)
        print("\nRetrieved Chunks:")
        for doc in result.get("source_documents", []):
            text = doc.page_content.strip()
            if len(text) > 200:
                text = text[:200].rsplit(" ", 1)[0] + "..."
            print(f'- "{text}"')
        print("\nLLM Response:")
        print(answer)


if __name__ == "__main__":
    main()
