import json
from typing import TypedDict

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from app.llm import (
    client,
    CALCULATOR_TOOL,
    CURRENT_TIME_TOOL,
    SEARCH_DOCUMENTS_TOOL,
)

from app.config import (
    DEEPSEEK_MODEL,
)

from app.tools import (
    TOOL_REGISTRY,
)


MAX_AGENT_STEPS = 5


class AgentState(TypedDict):
    messages: list[dict]
    document_id: str | None
    step_count: int


TOOLS = [
    CALCULATOR_TOOL,
    CURRENT_TIME_TOOL,
    SEARCH_DOCUMENTS_TOOL,
]


async def agent_node(
    state: AgentState,
) -> dict:

    print(
        f"\n===== LANGGRAPH AGENT STEP "
        f"{state['step_count'] + 1} ====="
    )

    response = (
        await client
        .chat
        .completions
        .create(
            model=DEEPSEEK_MODEL,
            messages=state["messages"],
            tools=TOOLS,
            tool_choice="auto",
        )
    )

    message = (
        response
        .choices[0]
        .message
    )

    print(
        "\nAssistant message:"
    )

    print(
        message
    )

    assistant_dict = {
        "role": "assistant",
        "content": (
            message.content
            or ""
        ),
    }

    if message.tool_calls:

        assistant_dict[
            "tool_calls"
        ] = []

        for tool_call in (
            message.tool_calls
        ):

            assistant_dict[
                "tool_calls"
            ].append(
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": (
                            tool_call
                            .function
                            .name
                        ),
                        "arguments": (
                            tool_call
                            .function
                            .arguments
                        ),
                    },
                }
            )

    return {
        "messages": (
            state["messages"]
            + [assistant_dict]
        ),
        "step_count": (
            state["step_count"]
            + 1
        ),
    }


async def tool_node(
    state: AgentState,
) -> dict:

    last_message = (
        state["messages"][-1]
    )

    tool_calls = (
        last_message.get(
            "tool_calls",
            [],
        )
    )

    new_messages = []

    for tool_call in tool_calls:

        function_name = (
            tool_call[
                "function"
            ][
                "name"
            ]
        )

        try:

            arguments = json.loads(
                tool_call[
                    "function"
                ][
                    "arguments"
                ]
            )

        except json.JSONDecodeError:

            arguments = {}


        print(
            "\n===== LANGGRAPH TOOL ====="
        )

        print(
            "Function:",
            function_name,
        )

        print(
            "Original arguments:",
            arguments,
        )


        if (
            function_name
            == "search_documents"
        ):

            arguments[
                "document_id"
            ] = state[
                "document_id"
            ]


        if (
            function_name
            not in TOOL_REGISTRY
        ):

            result = (
                f"Unknown tool: "
                f"{function_name}"
            )

        else:

            tool_function = (
                TOOL_REGISTRY[
                    function_name
                ]
            )

            try:

                result = tool_function(
                    **arguments
                )

            except Exception as e:

                result = (
                    f"Tool execution failed: "
                    f"{str(e)}"
                )


        print(
            "Final arguments:",
            arguments,
        )

        print(
            "Tool result:",
            result,
        )


        new_messages.append(
            {
                "role": "tool",
                "tool_call_id": (
                    tool_call["id"]
                ),
                "content": str(
                    result
                ),
            }
        )

    return {
        "messages": (
            state["messages"]
            + new_messages
        ),
    }


def route_after_agent(
    state: AgentState,
) -> str:

    if (
        state["step_count"]
        >= MAX_AGENT_STEPS
    ):

        return "end"

    last_message = (
        state["messages"][-1]
    )

    tool_calls = (
        last_message.get(
            "tool_calls"
        )
    )

    if tool_calls:

        return "tools"

    return "end"


def build_agent_graph():

    graph = StateGraph(
        AgentState
    )

    graph.add_node(
        "agent",
        agent_node,
    )

    graph.add_node(
        "tools",
        tool_node,
    )

    graph.add_edge(
        START,
        "agent",
    )

    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "end": END,
        },
    )

    graph.add_edge(
        "tools",
        "agent",
    )

    return graph.compile()


agent_graph = build_agent_graph()

async def langgraph_agent_chat(
    question: str,
    document_id: str | None = None,
) -> str:

    document_status = (
        "An uploaded document is available for this request. "
        "If the user's question refers to the document, PDF, "
        "resume, report, paper, course material, or its contents, "
        "you MUST call search_documents before answering."
        if document_id is not None
        else
        "No specific uploaded document is attached to this request. "
        "Use search_documents when the user explicitly asks to "
        "search the uploaded document knowledge base."
    )

    system_prompt = (
        "You are a helpful AI assistant with access to tools. "

        "Tool usage rules: "

        "1. Use calculator whenever arithmetic calculation "
        "is required. "

        "2. Use get_current_time whenever the user asks about "
        "the current date, year, or time. "

        "3. Use search_documents when the user asks about "
        "uploaded PDFs, resumes, reports, papers, course "
        "materials, or knowledge base content. "

        "4. When an uploaded document is available and the "
        "user refers to this document, this PDF, this resume, "
        "the report, or the paper, you MUST use "
        "search_documents. "

        "5. You may use multiple tools across multiple steps. "

        "6. Use previous tool results to decide what to do next. "

        "7. When answering from document search results, "
        "preserve source citations when available. "

        "8. Do not invent document contents, calculations, "
        "dates, or citations. "

        f"\n\nRuntime document status:\n"
        f"{document_status}"
    )

    initial_state: AgentState = {
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        "document_id": document_id,
        "step_count": 0,
    }

    result = await agent_graph.ainvoke(
        initial_state
    )

    final_message = (
        result["messages"][-1]
    )

    return (
        final_message.get(
            "content",
            ""
        )
    )