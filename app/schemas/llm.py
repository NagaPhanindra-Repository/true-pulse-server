from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    query: str = Field(min_length=1)
    entity_id: int = Field(gt=0, validation_alias="entityId")
    display_name: str = Field(min_length=1, validation_alias="displayName")
    top_k: Optional[int] = Field(default=None, gt=0, validation_alias="topK")


class AskResponse(BaseModel):
    response: str
