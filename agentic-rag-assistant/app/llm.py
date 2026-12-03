import json

from openai import AsyncOpenAI
from pydantic import BaseModel

from app.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
)

from app.tools import TOOL_REGISTRY

from app.rag.rag_service import build_context

# 创建 DeepSeek 客户端
client = AsyncOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
)


# 定义大模型结构化输出的数据格式
class LLMResult(BaseModel):
    answer: str
    category: str
    confidence: float


# 普通聊天 + Structured Output
async def chat_with_llm(question: str) -> LLMResult:
    response = await client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. "
                    "You must return ONLY valid JSON. "
                    "The JSON must contain exactly these three fields: "
                    "answer, category, confidence. "
                    "answer must be a string. "
                    "category must be a string describing the question type. "
                    "confidence must be a number between 0 and 1. "
                    "Do not include Markdown or any other text."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        temperature=0.3,
    )

    content = response.choices[0].message.content

    data = json.loads(content)

    result = LLMResult(**data)

    return result

# Streaming 聊天
async def stream_chat_with_llm(question: str):
    stream = await client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant.",
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        temperature=0.7,
        stream=True,
    )

    async for chunk in stream:
        # 某些流式 chunk 可能没有 choices
        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content is not None:
            yield content

MAX_AGENT_STEPS = 5
CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": (
            "Perform a basic mathematical calculation "
            "using two numbers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "a": {
                    "type": "number",
                    "description": "The first number.",
                },
                "b": {
                    "type": "number",
                    "description": "The second number.",
                },
                "operation": {
                    "type": "string",
                    "enum": [
                        "add",
                        "subtract",
                        "multiply",
                        "divide",
                    ],
                    "description": (
                        "The mathematical operation "
                        "to perform."
                    ),
                },
            },
            "required": [
                "a",
                "b",
                "operation",
            ],
        },
    },
}

CURRENT_TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": (
            "Get the current date and time "
            "for a specific timezone."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": (
                        "The IANA timezone name, "
                        "for example Asia/Tokyo, "
                        "Asia/Shanghai, "
                        "America/New_York."
                    ),
                },
            },
            "required": [
                "timezone",
            ],
        },
    },
}


SEARCH_DOCUMENTS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": (
            "Search the uploaded document knowledge base "
            "for information relevant to the user's question. "
            "Use this tool when the user asks about uploaded "
            "PDFs, resumes, reports, papers, course materials, "
            "or other document content."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "The search query used to retrieve "
                        "relevant document chunks."
                    ),
                },
            },
            "required": [
                "query"
            ],
        },
    },
}


async def agent_chat(
    question: str,
    document_id: str | None = None,
) -> str:

    document_status = (
        "An uploaded document is available for this request. "
        "If the user's question refers to the document, PDF, resume, "
        "report, paper, course material, or its contents, you MUST "
        "call the search_documents tool before answering."
        if document_id is not None
        else
        "No specific uploaded document is attached to this request. "
        "You may still use search_documents when the user explicitly "
        "asks to search the document knowledge base."
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant with access to tools. "

                "Tool usage rules: "

                "1. Use calculator whenever arithmetic calculation "
                "is required. Do not calculate arithmetic mentally. "

                "2. Use get_current_time whenever the user asks about "
                "the current date, current year, or current time. "

                "3. Use search_documents when the user asks about "
                "uploaded PDFs, resumes, reports, papers, course "
                "materials, or knowledge base content. "

                "4. When an uploaded document is available and the "
                "user refers to this document, this PDF, this resume, "
                "the report, or the paper, you MUST call "
                "search_documents before answering. "

                "5. You may call multiple tools across multiple steps. "
                "Use previous tool results to decide the next action. "

                "6. When answering from document search results, "
                "use only the retrieved information and preserve "
                "source citations when available. "

                "7. Do not invent document contents, tool results, "
                "dates, calculations, or citations. "

                f"\n\nRuntime document status:\n{document_status}"
            ),
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    tools = [
        CALCULATOR_TOOL,
        CURRENT_TIME_TOOL,
        SEARCH_DOCUMENTS_TOOL,
    ]

    for step in range(
        1,
        MAX_AGENT_STEPS + 1,
    ):

        print(
            f"\n===== AGENT STEP {step} ====="
        )

        response = (
            await client
            .chat
            .completions
            .create(
                model=DEEPSEEK_MODEL,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
        )

        assistant_message = (
            response
            .choices[0]
            .message
        )

        print(
            "\nAssistant message:"
        )

        print(
            assistant_message
        )

        print(
            "\nTool calls:"
        )

        print(
            assistant_message.tool_calls
        )


        if not assistant_message.tool_calls:

            return (
                assistant_message.content
                or ""
            )


        messages.append(
            assistant_message
        )


        for tool_call in (
            assistant_message.tool_calls
        ):

            function_name = (
                tool_call
                .function
                .name
            )

            try:

                arguments = json.loads(
                    tool_call
                    .function
                    .arguments
                )

            except json.JSONDecodeError:

                arguments = {}


            print(
                "\nFunction name:",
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
                ] = document_id


            if function_name not in TOOL_REGISTRY:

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


            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": (
                        tool_call.id
                    ),
                    "content": str(
                        result
                    ),
                }
            )


    return (
        "The agent reached the maximum "
        "number of tool steps without "
        "producing a final answer."
    )

async def rag_chat(
    question: str,
    document_id: str | None = None,
) -> str:

    context = build_context(
        query=question,
        top_k=3,
        document_id=document_id,
    )

    if not context.strip():

        return (
            "No relevant information "
            "was found in the document."
        )

    response = await client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a document question-answering assistant. "
                    "Answer only based on the provided context. "
                    "If the answer cannot be found, "
                    "say the document does not contain enough information. "
                    "When possible, cite the source using the "
                    "source label provided in the context. "
                    "Do not invent facts or citations."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n"
                    f"{context}\n\n"
                    f"Question:\n"
                    f"{question}"
                ),
            },
        ],
        temperature=0.2,
    )

    return (
        response
        .choices[0]
        .message
        .content
    )