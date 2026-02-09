from app.llm.workflow import create_workflow


from typing import Optional


class LlmService:
    def __init__(self):
        self._workflow = create_workflow()

    def ask(
        self,
        question: str,
        db,
        *,
        entity_id: int,
        display_name: str,
        top_k: Optional[int],
    ):
        result = self._workflow.invoke(
            {
                "question": question,
                "db": db,
                "entity_id": entity_id,
                "display_name": display_name,
                "top_k": top_k,
            }
        )
        return result["answer"]
