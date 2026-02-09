from langchain_openai import OpenAIEmbeddings

from app.core.config import settings

_embeddings = OpenAIEmbeddings(
    model=settings.openai_embedding_model,
    api_key=settings.openai_api_key or None,
)


def embed_query(text: str) -> list[float]:
    if not text:
        return []
    return _embeddings.embed_query(text)
