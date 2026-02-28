"""Prompt template for RAG answers."""
from langchain_core.prompts import PromptTemplate

context_prompt = PromptTemplate(
    template="""
You are a helpful assistant. Answer the question using ONLY the context provided below.
Do not use outside knowledge. If the answer is not in the context, say so clearly.

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question"],
)
