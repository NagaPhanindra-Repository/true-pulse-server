from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.business_document_chunk import BusinessDocumentChunk
from app.llm.embeddings import embed_query


def retrieve_similar_chunks(
    db: Session,
    query_vector: list[float],
    top_k: int,
    *,
    entity_id: Optional[int] = None,
    display_name: Optional[str] = None,
):
    stmt = select(BusinessDocumentChunk)
    if entity_id is not None:
        stmt = stmt.where(BusinessDocumentChunk.entity_id == entity_id)
    if display_name:
        stmt = stmt.where(BusinessDocumentChunk.display_name == display_name)
    stmt = (
        stmt.order_by(BusinessDocumentChunk.embedding.cosine_distance(query_vector))
        .limit(top_k)
    )
    return db.execute(stmt).scalars().all()


def retrieve_menu_chunks(
    db: Session,
    *,
    entity_id: int,
    display_name: str,
):
    stmt = (
        select(BusinessDocumentChunk)
        .where(BusinessDocumentChunk.entity_id == entity_id)
        .where(BusinessDocumentChunk.display_name == display_name)
        .order_by(BusinessDocumentChunk.chunk_index)
    )
    return db.execute(stmt).scalars().all()


def store_embedding(
    db: Session,
    *,
    content: str,
    document_id: int,
    business_id: str,
    entity_id: int,
    display_name: str,
    chunk_index: int,
    prev_content: Optional[str] = None,
    next_content: Optional[str] = None,
):
    vector = embed_query(content)
    doc = BusinessDocumentChunk(
        content=content,
        document_id=document_id,
        business_id=business_id,
        entity_id=entity_id,
        display_name=display_name,
        chunk_index=chunk_index,
        prev_content=prev_content,
        next_content=next_content,
        embedding=vector,
        embedding_dimension=len(vector),
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc.id
