import json
import operator

from typing import (
    Annotated,
    TypedDict,
)

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.checkpoint.sqlite.aio import (
    AsyncSqliteSaver,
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

#持久化记忆
MEMORY_DB_PATH = "data/agent_memory.db"


MAX_AGENT_STEPS = 5
MAX_CONVERSATION_TURNS = 6
SUMMARY_TRIGGER_TURNS = 8


class AgentState(
    TypedDict,
    total=False,
):
    messages: Annotated[
        list[dict],
        operator.add,
    ]

    document_id: str | None

    step_count: int

    conversation_summary: str #这个字段专门存历史总结。

    tools_used: Annotated[
        list[str],
        operator.add,
    ]#每执行一个 Tool，都追加记录

    retrieved_contexts: Annotated[
        list[str],
        operator.add,
    ]#让 Evaluation 能拿到真正的 RAG Context。

    tool_observations: Annotated[
        list[str],
        operator.add,
    ]

TOOLS = [
    CALCULATOR_TOOL,
    CURRENT_TIME_TOOL,
    SEARCH_DOCUMENTS_TOOL,
]


def get_recent_messages(
    messages: list[dict],
    max_turns: int = MAX_CONVERSATION_TURNS,
) -> list[dict]:

    if not messages:
        return []

    user_message_indices = []

    for index, message in enumerate(
        messages
    ):

        if (
            message.get("role")
            == "user"
        ):

            user_message_indices.append(
                index
            )

    if (
        len(user_message_indices)
        <= max_turns
    ):

        return messages

    start_index = (
        user_message_indices[
            -max_turns
        ]
    )

    return messages[
        start_index:
    ]

#总结函数
async def generate_conversation_summary(
    messages: list[dict],
    previous_summary: str = "",
) -> str:

    if not messages:
        return previous_summary

    summary_input = []

    for message in messages:

        role = message.get(
            "role",
            ""
        )

        content = message.get(
            "content",
            ""
        )

        if not content:
            continue

        summary_input.append(
            f"{role}: {content}"
        )

    conversation_text = "\n".join(
        summary_input
    )

    response = (
        await client
        .chat
        .completions
        .create(
            model=DEEPSEEK_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You summarize conversation history "
                        "for an AI assistant. "
                        "Preserve important facts, user goals, "
                        "document references, decisions, constraints, "
                        "and unresolved tasks. "
                        "Keep the summary concise. "
                        "Do not invent information."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Previous summary:\n"
                        f"{previous_summary}\n\n"
                        f"Conversation history:\n"
                        f"{conversation_text}"
                    ),
                },
            ],
            temperature=0.2,
        )
    )

    return (
        response
        .choices[0]
        .message
        .content
        or previous_summary
    )
#用来判断是否需要 Summary
def count_user_turns(
    messages: list[dict],
) -> int:

    return sum(
        1
        for message in messages
        if message.get("role") == "user"
    )

#用于取“窗口之前的旧消息”
def get_old_messages(
    messages: list[dict],
    max_turns: int = MAX_CONVERSATION_TURNS,
) -> list[dict]:

    user_message_indices = []

    for index, message in enumerate(
        messages
    ):

        if (
            message.get("role")
            == "user"
        ):

            user_message_indices.append(
                index
            )

    if (
        len(user_message_indices)
        <= max_turns
    ):

        return []

    start_index = (
        user_message_indices[
            -max_turns
        ]
    )

    return messages[
        :start_index
    ]

def build_system_prompt(
    document_id: str | None,
) -> str:

    document_status = (
        "An uploaded document is available "
        "for this conversation. "
        "If the user's question refers to "
        "the document, PDF, resume, report, "
        "paper, course material, or its contents, "
        "you MUST call search_documents "
        "before answering."
        if document_id is not None
        else
        "No uploaded document is currently "
        "associated with this conversation."
    )

    return (
        "You are a helpful AI assistant "
        "with access to tools. "

        "Tool usage rules: "

        "1. Use calculator whenever arithmetic "
        "calculation is required. "

        "2. Use get_current_time whenever the "
        "user asks about the current date, "
        "year, or time. "

        "3. Use search_documents when the user "
        "asks about uploaded PDFs, resumes, "
        "reports, papers, course materials, "
        "or knowledge base content. "

        "4. When an uploaded document is "
        "available and the user refers to "
        "this document, this PDF, this resume, "
        "the report, the paper, or refers back "
        "to information discussed earlier from "
        "that document, you MUST use "
        "search_documents when retrieval is needed. "

        "5. You may use multiple tools across "
        "multiple steps. "

        "6. Use previous messages and tool results "
        "to understand follow-up questions. "

        "7. When answering from document search "
        "results, preserve source citations "
        "when available. "

        "8. Do not invent document contents, "
        "calculations, dates, or citations. "

        "9. If document information is used anywhere in the reasoning, "
        "the final answer MUST preserve at least one corresponding "
        "source citation from the document search result. "

        "10. Keep the final answer focused on the user's question. "
        "Do not add speculative or unnecessary conclusions that are "
        "not needed to answer the request. "

        f"\n\nRuntime document status:\n"
        f"{document_status}"
    )


async def agent_node(
    state: AgentState,
) -> dict:

    step_count = state.get(
        "step_count",
        0,
    )

    document_id = state.get(
        "document_id"
    )

    print(
        f"\n===== LANGGRAPH AGENT STEP "
        f"{step_count + 1} ====="
    )

    system_message = {
        "role": "system",
        "content": build_system_prompt(
            document_id=document_id
        ),
    }

    all_messages = state.get(
        "messages",
        [],
    )

    conversation_summary = (
        state.get(
            "conversation_summary",
            "",
        )
    )

    user_turns = count_user_turns(
        all_messages
    )


    if (
        user_turns
        > SUMMARY_TRIGGER_TURNS
    ):

        old_messages = (
            get_old_messages(
                messages=all_messages,
                max_turns=MAX_CONVERSATION_TURNS,
            )
        )

        if old_messages:

            conversation_summary = (
                await generate_conversation_summary(
                    messages=old_messages,
                    previous_summary=conversation_summary,
                )
            )


    recent_messages = (
        get_recent_messages(
            messages=all_messages,
            max_turns=MAX_CONVERSATION_TURNS,
        )
    )


    print(
        "\nConversation messages:"
    )

    print(
        len(all_messages)
    )

    print(
        "Messages sent to LLM:"
    )

    print(
        len(recent_messages)
    )

#如果 Summary 存在，就追加：
    model_messages = [
        system_message,
    ]

    if conversation_summary:

        model_messages.append(
            {
                "role": "system",
                "content": (
                    "Conversation summary:\n"
                    f"{conversation_summary}"
                ),
            }
        )
#最后再追加最近消息
    model_messages.extend(
        recent_messages
    )

    response = (
        await client
        .chat
        .completions
        .create(
            model=DEEPSEEK_MODEL,
            messages=model_messages,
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

    print(
        "\nTool calls:"
    )

    print(
        message.tool_calls
    )
    
#测试的时候你能看到 Summary 什么时候出现
    print(
    "User turns:",
    user_turns,
    )

    print(
        "Conversation summary:"
    )

    print(
        conversation_summary
        if conversation_summary
        else "(empty)"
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
        "messages": [
            assistant_dict
        ],
        "step_count": (
            step_count + 1
        ),
        "conversation_summary": (
            conversation_summary
        ),
    }


async def tool_node(
    state: AgentState,
) -> dict:

    messages = state.get(
        "messages",
        [],
    )

    last_message = (
        messages[-1]
    )

    tool_calls = (
        last_message.get(
            "tool_calls",
            [],
        )
    )

    new_messages = []
    used_tools = []
    retrieved_contexts = []
    tool_observations = []

    for tool_call in tool_calls:

        function_name = (
            tool_call[
                "function"
            ][
                "name"
            ]
        )
        used_tools.append(
            function_name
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
            ] = state.get(
                "document_id"
            )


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

                tool_observations.append(
                (
                    f"Tool: {function_name}\n"
                    f"Arguments: {arguments}\n"
                    f"Result: {result}"
                )
            )

                if (
                    function_name
                    == "search_documents"
                ):

                    retrieved_contexts.append(
                        str(result)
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
        "messages": new_messages,
        "tools_used": used_tools,
        "retrieved_contexts": (
            retrieved_contexts
        ),
         "tool_observations": tool_observations,
    }


def route_after_agent(
    state: AgentState,
) -> str:

    step_count = state.get(
        "step_count",
        0,
    )

    if (
        step_count
        >= MAX_AGENT_STEPS
    ):

        return "end"

    messages = state.get(
        "messages",
        [],
    )

    if not messages:

        return "end"

    last_message = (
        messages[-1]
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

    return graph



async def langgraph_agent_chat(
    question: str,
    thread_id: str,
    document_id: str | None = None,
) -> str:

    initial_state: AgentState = {
        "messages": [
            {
                "role": "user",
                "content": question,
            }
        ],
        "step_count": 0,
    }

    if document_id is not None:

        initial_state[
            "document_id"
        ] = document_id


    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }


    graph_builder = (
        build_agent_graph()
    )


    async with (
        AsyncSqliteSaver.from_conn_string(
            MEMORY_DB_PATH
        )
    ) as checkpointer:

        await checkpointer.setup()

        agent_graph = (
            graph_builder.compile(
                checkpointer=checkpointer
            )
        )

        result = await agent_graph.ainvoke(
            initial_state,
            config=config,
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

#删除线程
async def delete_thread_memory(
    thread_id: str,
) -> None:

    async with (
        AsyncSqliteSaver.from_conn_string(
            MEMORY_DB_PATH
        )
    ) as checkpointer:

        await checkpointer.setup()

        await checkpointer.adelete_thread(
            thread_id
        )

async def evaluate_agent_chat(
    question: str,
    thread_id: str,
    document_id: str | None = None,
) -> dict:

    initial_state: AgentState = {
        "messages": [
            {
                "role": "user",
                "content": question,
            }
        ],
        "step_count": 0,
        "tools_used": [],
        "retrieved_contexts": [],
        "tool_observations": [],
    }

    if document_id is not None:

        initial_state[
            "document_id"
        ] = document_id

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    graph_builder = (
        build_agent_graph()
    )

    async with (
        AsyncSqliteSaver.from_conn_string(
            MEMORY_DB_PATH
        )
    ) as checkpointer:

        await checkpointer.setup()

        agent_graph = (
            graph_builder.compile(
                checkpointer=checkpointer
            )
        )

        result = await agent_graph.ainvoke(
            initial_state,
            config=config,
        )

    final_message = (
        result["messages"][-1]
    )

    return {
        "answer": final_message.get(
            "content",
            "",
        ),
        "tools_used": result.get(
            "tools_used",
            [],
        ),
        "retrieved_contexts": result.get(
            "retrieved_contexts",
            [],
        ),
        "tool_observations": result.get(
            "tool_observations",
            [],
        ),
    }