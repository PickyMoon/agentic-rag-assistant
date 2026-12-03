import asyncio

from app.llm import rag_chat


async def main():

    question = (
        "这份简历的应聘岗位是什么？"
    )

    answer = await rag_chat(
        question=question
    )

    print(
        "\n===== RAG ANSWER ====="
    )

    print(answer)


asyncio.run(main())