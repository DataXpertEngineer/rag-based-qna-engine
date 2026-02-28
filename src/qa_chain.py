"""RAG QA using ConversationalRetrievalChain (retrieve + chat history + LLM)."""
from langchain_classic.chains import ConversationalRetrievalChain

import prompt


def get_chain(retriever, llm):
    """Build ConversationalRetrievalChain with our QA prompt."""
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        combine_docs_chain_kwargs={"prompt": prompt.context_prompt},
        return_source_documents=True,
    )
