import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.llm import AskRequest, AskResponse
from app.services.llm_service import LlmService

router = APIRouter(prefix="/llm", tags=["llm"])
logger = logging.getLogger(__name__)
_service = LlmService()


@router.post("/ask", response_model=AskResponse)
def ask_llm(payload: AskRequest, db: Session = Depends(get_db)):
    question = payload.query.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")
    display_name = payload.display_name.strip()
    if not display_name:
        raise HTTPException(status_code=400, detail="Display name is required.")

    logger.debug("/llm/ask called, question_len=%s", len(question))
    answer = _service.ask(
        question,
        db,
        entity_id=payload.entity_id,
        display_name=display_name,
        top_k=payload.top_k,
    )
    logger.debug("/llm/ask completed")
    return AskResponse(response=answer)
