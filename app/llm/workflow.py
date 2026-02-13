import json
import logging
import re
from typing import Optional, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from app.core.config import settings
from app.db.repositories.document_chunks import retrieve_menu_chunks
from app.llm.rag import build_prompt, retrieve_chunks

logger = logging.getLogger(__name__)


class WorkflowState(TypedDict, total=False):
    question: str
    db: object
    entity_id: int
    display_name: str
    top_k: Optional[int]
    chunks: list
    menu_chunks: list
    menu_text: str
    menu_items: list[str]
    requested_items: list[str]
    missing_items: list[str]
    is_place_order: bool
    answer: str


def _normalize_item(value: str) -> str:
    return " ".join(value.lower().strip().split())


def _parse_json_list(raw_text: str) -> list[str]:
    text = (raw_text or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", text)
        if not match:
            logger.warning("Failed to parse JSON list from LLM output")
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON list from LLM output")
            return []
    if not isinstance(data, list):
        return []
    cleaned = []
    for item in data:
        text = str(item).strip()
        if text:
            cleaned.append(text)
    return cleaned


def _parse_bool(raw_text: str) -> bool:
    text = (raw_text or "").strip().lower()
    if text in {"true", "yes"}:
        return True
    if text in {"false", "no"}:
        return False
    match = re.search(r"\b(true|false|yes|no)\b", text)
    if not match:
        return False
    return match.group(1) in {"true", "yes"}


def _is_place_order(llm: ChatOpenAI, question: str) -> bool:
    if not question:
        return False
    prompt = (
        "Classify whether the customer request is about placing a food order. "
        "Respond with true or false only.\n\n"
        f"Request: {question}"
    )
    response = llm.invoke(prompt)
    content = getattr(response, "content", "") or ""
    return _parse_bool(content)


def _extract_menu_items(llm: ChatOpenAI, menu_text: str) -> list[str]:
    if not menu_text:
        return []
    prompt = (
        "Extract all distinct menu items from the menu text below. "
        "Return a JSON array of item names only."
        "\n\nMenu Text:\n"
        f"{menu_text}"
    )
    response = llm.invoke(prompt)
    content = getattr(response, "content", "") or ""
    return _parse_json_list(content)


def _extract_requested_items(llm: ChatOpenAI, question: str) -> list[str]:
    if not question:
        return []
    prompt = (
        "From the customer request below, extract the ordered items. "
        "Return a JSON array of item names only."
        "\n\nCustomer Request:\n"
        f"{question}"
    )
    response = llm.invoke(prompt)
    content = getattr(response, "content", "") or ""
    return _parse_json_list(content)


def create_workflow():
    llm = ChatOpenAI(
        model_name=settings.openai_chat_model,
        api_key=settings.openai_api_key or None,
    )
    logger.info("Entity workflow created with model=%s", settings.openai_chat_model)

    def fetch_chunks(state: WorkflowState) -> WorkflowState:
        chunks = retrieve_chunks(
            state["db"],
            state["question"],
            entity_id=state["entity_id"],
            display_name=state["display_name"],
            top_k=state.get("top_k"),
        )
        return {"chunks": chunks}

    def build_menu(state: WorkflowState) -> WorkflowState:
        menu_chunks = retrieve_menu_chunks(
            state["db"],
            entity_id=state["entity_id"],
            display_name=state["display_name"],
        )
        menu_text = "\n".join(
            chunk.content for chunk in menu_chunks if getattr(chunk, "content", None)
        )
        return {"menu_chunks": menu_chunks, "menu_text": menu_text}

    def extract_menu_items(state: WorkflowState) -> WorkflowState:
        menu_items = _extract_menu_items(llm, state.get("menu_text", ""))
        return {"menu_items": menu_items}

    def extract_requested_items(state: WorkflowState) -> WorkflowState:
        requested_items = _extract_requested_items(llm, state.get("question", ""))
        return {"requested_items": requested_items}

    def detect_order_intent(state: WorkflowState) -> WorkflowState:
        is_place_order = _is_place_order(llm, state.get("question", ""))
        return {"is_place_order": is_place_order}

    def answer_general_question(state: WorkflowState) -> WorkflowState:
        prompt = build_prompt(state.get("question", ""), state.get("chunks", []))
        response = llm.invoke(prompt)
        answer = getattr(response, "content", "") or ""
        return {"answer": answer}

    def check_availability(state: WorkflowState) -> WorkflowState:
        menu_items = state.get("menu_items", [])
        requested_items = state.get("requested_items", [])
        menu_lookup = {_normalize_item(item) for item in menu_items}
        missing_items = [
            item
            for item in requested_items
            if _normalize_item(item) not in menu_lookup
        ]
        return {"missing_items": missing_items}

    def respond_available(state: WorkflowState) -> WorkflowState:
        requested_items = state.get("requested_items", [])
        items_text = ", ".join(requested_items) if requested_items else "your items"
        answer = f"Order placed for {items_text}. Pickup in 30 minutes."
        return {"answer": answer}

    def respond_missing(state: WorkflowState) -> WorkflowState:
        missing_items = state.get("missing_items", [])
        missing_text = ", ".join(missing_items) if missing_items else "items"
        answer = (
            f"These items are not available: {missing_text}. "
            "Please update the items to proceed."
        )
        return {"answer": answer}

    def route_by_availability(state: WorkflowState) -> str:
        return "missing" if state.get("missing_items") else "available"

    def route_by_intent(state: WorkflowState) -> str:
        return "place_order" if state.get("is_place_order") else "general"

    graph = StateGraph(WorkflowState)
    graph.add_node("fetch_chunks", fetch_chunks)
    graph.add_node("detect_order_intent", detect_order_intent)
    graph.add_node("answer_general_question", answer_general_question)
    graph.add_node("build_menu", build_menu)
    graph.add_node("extract_menu_items", extract_menu_items)
    graph.add_node("extract_requested_items", extract_requested_items)
    graph.add_node("check_availability", check_availability)
    graph.add_node("respond_available", respond_available)
    graph.add_node("respond_missing", respond_missing)

    graph.set_entry_point("fetch_chunks")
    graph.add_edge("fetch_chunks", "detect_order_intent")
    graph.add_conditional_edges(
        "detect_order_intent",
        route_by_intent,
        {
            "general": "answer_general_question",
            "place_order": "build_menu",
        },
    )
    graph.add_edge("answer_general_question", END)
    graph.add_edge("build_menu", "extract_menu_items")
    graph.add_edge("extract_menu_items", "extract_requested_items")
    graph.add_edge("extract_requested_items", "check_availability")
    graph.add_conditional_edges(
        "check_availability",
        route_by_availability,
        {
            "available": "respond_available",
            "missing": "respond_missing",
        },
    )
    graph.add_edge("respond_available", END)
    graph.add_edge("respond_missing", END)

    return graph.compile()

