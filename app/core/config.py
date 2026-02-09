from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
	model_config = SettingsConfigDict(
		env_file=".env",
		env_file_encoding="utf-8",
		case_sensitive=False,
	)

	database_url: str = Field(default="", alias="DATABASE_URL")
	openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
	openai_chat_model: str = Field(default="gpt-4o", alias="OPENAI_CHAT_MODEL")
	openai_embedding_model: str = Field(
		default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL"
	)
	rag_top_k: int = Field(default=3, alias="RAG_TOP_K")
	log_level: str = Field(default="INFO", alias="LOG_LEVEL")


settings = Settings()
