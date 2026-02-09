from typing import Optional

from app.core.config import settings
from app.db.repositories.document_chunks import retrieve_similar_chunks
from app.llm.embeddings import embed_query


def retrieve_chunks(
    db,
    question: str,
    *,
    entity_id: int,
    display_name: str,
    top_k: Optional[int],
):
    if not question:
        return []

    vector = embed_query(question)
    if not vector:
        return []

    chunks = retrieve_similar_chunks(
        db,
        vector,
        top_k or settings.rag_top_k,
        entity_id=entity_id,
        display_name=display_name,
    )
    if chunks or not display_name:
        return chunks

    return retrieve_similar_chunks(
        db,
        vector,
        top_k or settings.rag_top_k,
        entity_id=None,
        display_name=display_name,
    )


def build_prompt(question: str, chunks):
    if not chunks:
        return question

    context = "\n\n".join(chunk.content for chunk in chunks if chunk.content)
    return (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you do not know.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}"
    )
