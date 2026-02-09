from sqlalchemy import Column, DateTime, Index, Integer, String, Text
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector

from app.db.base import Base


class BusinessDocumentChunk(Base):
    __tablename__ = "business_document_chunks"
    __table_args__ = (
        Index("idx_doc_chunks_document_id", "document_id"),
        Index("idx_doc_chunks_business_id", "business_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, nullable=False)
    business_id = Column(String, nullable=False)
    entity_id = Column(Integer, nullable=False)
    display_name = Column(String, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    prev_content = Column(Text)
    next_content = Column(Text)
    embedding = Column(Vector)
    embedding_dimension = Column(Integer, nullable=False)
    created_at = Column(DateTime, nullable=False, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())
