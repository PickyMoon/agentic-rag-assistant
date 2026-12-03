import asyncio
import uuid

from app.agent_graph import (
    evaluate_agent_chat,
)


TEST_CASES = [
    {
        "name": "normal_chat",
        "question": "你好，请简单介绍一下你自己。",
        "expected_tools": [],
        "expected_keywords": [],
        "document_id": None,
    },
    {
        "name": "calculator",
        "question": "237.8乘以42.6是多少？",
        "expected_tools": [
            "calculator"
        ],
        "expected_keywords": [
            "10130.28"
        ],
        "document_id": None,
    },
    {
        "name": "current_time",
        "question": "东京现在几点？",
        "expected_tools": [
            "get_current_time"
        ],
        "expected_keywords": [],
        "document_id": None,
    },
    {
    "name": "resume_rag",
    "question": (
        "这份简历的应聘岗位是什么？"
    ),
    "expected_tools": [
        "search_documents"
    ],
    "expected_keywords": [
        "嵌入式软件开发工程师"
    ],
    "document_id": (
        "2d331b71-029a-4630-800c-f04a5d329113"
    ),
},
{
    "name": "multi_step_agent",
    "question": (
        "查一下这份简历的本科毕业年份，"
        "再计算从毕业年份到今年相差多少年。"
    ),
    "expected_tools": [
        "search_documents",
        "get_current_time",
        "calculator",
    ],
    "expected_keywords": [
        "2025",
    ],
    "document_id": (
        "2d331b71-029a-4630-800c-f04a5d329113"
    ),
},
]


def calculate_routing_score(
    expected_tools: list[str],
    actual_tools: list[str],
) -> float:

    return (
        1.0
        if set(expected_tools)
        == set(actual_tools)
        else 0.0
    )


def calculate_keyword_score(
    answer: str,
    expected_keywords: list[str],
) -> float:

    if not expected_keywords:
        return 1.0

    matches = 0

    for keyword in expected_keywords:

        if (
            keyword.lower()
            in answer.lower()
        ):
            matches += 1

    return (
        matches
        / len(expected_keywords)
    )


async def main():

    routing_scores = []
    keyword_scores = []

    for index, case in enumerate(
        TEST_CASES,
        start=1,
    ):

        print(
            f"\n===== TEST {index} ====="
        )

        print(
            "Name:",
            case["name"],
        )

        thread_id = (
            f"eval-{uuid.uuid4()}"
        )

        result = await evaluate_agent_chat(
            question=case["question"],
            thread_id=thread_id,
            document_id=case[
                "document_id"
            ],
        )

        answer = result["answer"]
        tools_used = result[
            "tools_used"
        ]

        routing_score = (
            calculate_routing_score(
                expected_tools=case[
                    "expected_tools"
                ],
                actual_tools=tools_used,
            )
        )

        keyword_score = (
            calculate_keyword_score(
                answer=answer,
                expected_keywords=case[
                    "expected_keywords"
                ],
            )
        )

        routing_scores.append(
            routing_score
        )

        keyword_scores.append(
            keyword_score
        )

        print(
            "Question:",
            case["question"],
        )

        print(
            "Expected tools:",
            case["expected_tools"],
        )

        print(
            "Actual tools:",
            tools_used,
        )

        print(
            "Routing score:",
            routing_score,
        )

        print(
            "Answer:",
            answer,
        )

        print(
            "Keyword score:",
            keyword_score,
        )


    total = len(
        TEST_CASES
    )


    routing_accuracy = (
        sum(routing_scores)
        / total
    )

    answer_keyword_accuracy = (
        sum(keyword_scores)
        / total
    )


    print(
        "\n=============================="
    )

    print(
        "AGENT EVALUATION RESULTS"
    )

    print(
        "=============================="
    )

    print(
        f"Tool Routing Accuracy: "
        f"{routing_accuracy:.3f}"
    )

    print(
        f"Keyword Answer Score: "
        f"{answer_keyword_accuracy:.3f}"
    )


asyncio.run(
    main()
)