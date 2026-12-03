from datetime import datetime
from zoneinfo import ZoneInfo

from app.rag.rag_service import (
    build_context,
    DocumentNotFoundError,
)


def calculator(
    a: float,
    b: float,
    operation: str,
) -> float:

    if operation == "add":
        return a + b

    if operation == "subtract":
        return a - b

    if operation == "multiply":
        return a * b

    if operation == "divide":

        if b == 0:
            raise ValueError(
                "Cannot divide by zero."
            )

        return a / b

    raise ValueError(
        f"Unsupported operation: {operation}"
    )


def get_current_time(
    timezone: str,
) -> str:

    try:

        zone = ZoneInfo(
            timezone
        )

    except Exception:

        raise ValueError(
            f"Invalid timezone: {timezone}"
        )

    now = datetime.now(
        zone
    )

    return now.strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )


def search_documents(
    query: str,
    document_id: str | None = None,
) -> str:

    try:

        context = build_context(
            query=query,
            top_k=3,
            document_id=document_id,
        )

    except DocumentNotFoundError as e:

        return (
            f"Document search failed: {str(e)}"
        )

    if not context.strip():

        return (
            "No relevant information was "
            "found in the uploaded documents."
        )

    return context


TOOL_REGISTRY = {
    "calculator": calculator,
    "get_current_time": get_current_time,
    "search_documents": search_documents,
}