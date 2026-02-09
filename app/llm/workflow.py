import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from app.core.config import settings
from app.llm.rag import build_prompt, retrieve_chunks

logger = logging.getLogger(__name__)


def create_workflow():
    llm = ChatOpenAI(
        model_name=settings.openai_chat_model,
        api_key=settings.openai_api_key or None,
    )
    logger.info("Entity workflow created with model=%s", settings.openai_chat_model)

    def _safe_json_loads(text: str):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None

    def _detect_order_intent(question: str):
        system_prompt = (
            "You are a classifier for food ordering intent. "
            "Return JSON only with keys: is_order (true/false), items (array of strings)."
        )
        user_prompt = (
            "User query:\n"
            f"{question}\n\n"
            "If the user wants to place an order, extract item names they want to order. "
            "If no items are specified, return an empty array."
        )
        response = llm.invoke([
            ("system", system_prompt),
            ("user", user_prompt),
        ])
        payload = _safe_json_loads(response.content or "")
        if not isinstance(payload, dict):
            return {"is_order": False, "items": []}

        is_order = bool(payload.get("is_order"))
        items = payload.get("items") or []
        if not isinstance(items, list):
            items = []
        cleaned_items = [str(item).strip() for item in items if str(item).strip()]
        return {"is_order": is_order, "items": cleaned_items}

    def _check_menu_items(items: list[str], chunks):
        if not chunks:
            return {
                "all_available": False,
                "unavailable_items": items,
            }

        context = "\n\n".join(chunk.content for chunk in chunks if chunk.content)
        system_prompt = (
            "You are checking menu availability. "
            "Return JSON only with keys: all_available (true/false), "
            "unavailable_items (array of strings)."
        )
        user_prompt = (
            "Menu context:\n"
            f"{context}\n\n"
            "Requested items:\n"
            f"{', '.join(items)}\n\n"
            "Based on the menu context only, list which requested items are NOT available."
        )
        response = llm.invoke([
            ("system", system_prompt),
            ("user", user_prompt),
        ])
        payload = _safe_json_loads(response.content or "")
        if not isinstance(payload, dict):
            return {"all_available": False, "unavailable_items": items}

        unavailable = payload.get("unavailable_items") or []
        if not isinstance(unavailable, list):
            unavailable = []
        cleaned_unavailable = [
            str(item).strip() for item in unavailable if str(item).strip()
        ]
        all_available = bool(payload.get("all_available")) and not cleaned_unavailable
        if cleaned_unavailable:
            all_available = False
        return {
            "all_available": all_available,
            "unavailable_items": cleaned_unavailable,
        }

    def _run_parallel_prep(
        question: str,
        db,
        *,
        entity_id: int,
        display_name: str,
        top_k: Optional[int],
    ):
        def _detect_task():
            return _detect_order_intent(question)

        def _retrieve_task():
            return retrieve_chunks(
                db,
                question,
                entity_id=entity_id,
                display_name=display_name,
                top_k=top_k,
            )

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                intent_future = executor.submit(_detect_task)
                chunks_future = executor.submit(_retrieve_task)
                return intent_future.result(), chunks_future.result()
        except Exception:
            logger.exception("Parallel prep failed; falling back to sequential.")
            return _detect_task(), _retrieve_task()

    def node_prepare(state: dict):
        question = state.get("question")
        db = state.get("db")
        entity_id = state.get("entity_id")
        display_name = state.get("display_name")
        top_k = state.get("top_k")
        logger.info(
            "Generating response, question_len=%s", len(question) if question else 0
        )
        order_intent, qa_chunks = _run_parallel_prep(
            question or "",
            db,
            entity_id=entity_id,
            display_name=display_name,
            top_k=top_k,
        )
        items = order_intent.get("items") if isinstance(order_intent, dict) else []
        if not isinstance(items, list):
            items = []
        return {
            "question": question,
            "db": db,
            "entity_id": entity_id,
            "display_name": display_name,
            "top_k": top_k,
            "order_intent": order_intent,
            "order_items": items,
            "qa_chunks": qa_chunks,
        }

    def route_from_prepare(state: dict):
        order_intent = state.get("order_intent") or {}
        if order_intent.get("is_order"):
            items = state.get("order_items") or []
            if not items:
                return "order_require_items"
            return "order_retrieve_menu"
        return "qa_generate"

    def node_order_require_items(state: dict):
        return {
            "answer": (
                "Please share the items you would like to order. "
                "For example: veg biriyani, paneer tikka, coke."
            )
        }

    def node_order_retrieve_menu(state: dict):
        db = state.get("db")
        entity_id = state.get("entity_id")
        display_name = state.get("display_name")
        top_k = state.get("top_k")
        items = state.get("order_items") or []
        if db is None:
            return {
                "answer": "Order could not be processed. Please try again shortly."
            }
        menu_query = "menu items: " + ", ".join(items)
        menu_chunks = retrieve_chunks(
            db,
            menu_query,
            entity_id=entity_id,
            display_name=display_name,
            top_k=top_k,
        )
        return {"menu_chunks": menu_chunks}

    def node_order_check_availability(state: dict):
        items = state.get("order_items") or []
        menu_chunks = state.get("menu_chunks") or []
        availability = _check_menu_items(items, menu_chunks)
        if availability["all_available"]:
            return {
                "answer": "Order placed. Please come and pick up after 30 minutes."
            }

        unavailable_items = availability["unavailable_items"]
        if unavailable_items:
            unavailable_text = ", ".join(unavailable_items)
            return {
                "answer": (
                    "These items are not available: "
                    f"{unavailable_text}. Please share a new list to place the order."
                )
            }
        return {
            "answer": (
                "Some requested items are not available. "
                "Please share a new list to place the order."
            )
        }

    def node_qa_generate(state: dict):
        question = state.get("question")
        db = state.get("db")
        entity_id = state.get("entity_id")
        display_name = state.get("display_name")
        top_k = state.get("top_k")
        chunks = state.get("qa_chunks")
        if chunks is None:
            chunks = retrieve_chunks(
                db,
                question,
                entity_id=entity_id,
                display_name=display_name,
                top_k=top_k,
            )
        logger.info("Retrieved %s chunks for context", len(chunks))
        prompt = build_prompt(question, chunks)
        answer = llm.invoke(prompt)
        logger.info("Generation completed")
        return {"answer": answer.content}

    workflow = StateGraph(dict)
    workflow.add_node("prepare", node_prepare)
    workflow.add_node("order_require_items", node_order_require_items)
    workflow.add_node("order_retrieve_menu", node_order_retrieve_menu)
    workflow.add_node("order_check_availability", node_order_check_availability)
    workflow.add_node("qa_generate", node_qa_generate)

    workflow.set_entry_point("prepare")
    workflow.add_conditional_edges(
        "prepare",
        route_from_prepare,
        {
            "order_require_items": "order_require_items",
            "order_retrieve_menu": "order_retrieve_menu",
            "qa_generate": "qa_generate",
        },
    )
    workflow.add_edge("order_retrieve_menu", "order_check_availability")
    workflow.add_edge("order_require_items", END)
    workflow.add_edge("order_check_availability", END)
    workflow.add_edge("qa_generate", END)

    return workflow.compile()
