import asyncio
import uuid

from app.agent_graph import (
    evaluate_agent_chat,
)

from app.evaluation import (
    evaluate_answer,
)


TEST_CASES = [
    {
        "name": "resume_position",
        "question": (
            "这份简历的应聘岗位是什么？"
        ),
        "document_id": (
            "2d331b71-029a-4630-800c-f04a5d329113"
        ),
    },
    {
        "name": "resume_major",
        "question": (
            "这份简历的本科专业是什么？"
        ),
        "document_id": (
            "2d331b71-029a-4630-800c-f04a5d329113"
        ),
    },
    {
        "name": "multi_step",
        "question": (
            "查一下这份简历的本科毕业年份，"
            "再计算从毕业年份到今年相差多少年。"
        ),
        "document_id": (
            "2d331b71-029a-4630-800c-f04a5d329113"
        ),
    },
]


async def main():

    correctness_scores = []
    groundedness_scores = []
    citation_scores = []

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
            f"answer-eval-"
            f"{uuid.uuid4()}"
        )

        agent_result = (
            await evaluate_agent_chat(
                question=case[
                    "question"
                ],
                thread_id=thread_id,
                document_id=case[
                    "document_id"
                ],
            )
        )

        answer = agent_result[
            "answer"
        ]

        contexts = agent_result.get(
            "retrieved_contexts",
            [],
        )

        tool_observations = agent_result.get(
            "tool_observations",
            [],
        )

        context = "\n\n".join(
            [
                "Retrieved document contexts:",
                *contexts,
                "Tool observations:",
                *tool_observations,
            ]
        )

        evaluation = (
            await evaluate_answer(
                question=case[
                    "question"
                ],
                context=context,
                answer=answer,
            )
        )

        correctness_scores.append(
            evaluation.correctness
        )

        groundedness_scores.append(
            evaluation.groundedness
        )

        citation_scores.append(
            evaluation.citation_quality
        )

        print(
            "Question:",
            case["question"],
        )

        print(
            "Answer:",
            answer,
        )

        print(
            "Correctness:",
            evaluation.correctness,
        )

        print(
            "Groundedness:",
            evaluation.groundedness,
        )

        print(
            "Citation quality:",
            evaluation.citation_quality,
        )

        print(
            "Reason:",
            evaluation.reason,
        )


    total = len(
        TEST_CASES
    )

    avg_correctness = (
        sum(correctness_scores)
        / total
    )

    avg_groundedness = (
        sum(groundedness_scores)
        / total
    )

    avg_citation = (
        sum(citation_scores)
        / total
    )


    print(
        "\n=============================="
    )

    print(
        "ANSWER EVALUATION RESULTS"
    )

    print(
        "=============================="
    )

    print(
        f"Correctness: "
        f"{avg_correctness:.3f}"
    )

    print(
        f"Groundedness: "
        f"{avg_groundedness:.3f}"
    )

    print(
        f"Citation Quality: "
        f"{avg_citation:.3f}"
    )


asyncio.run(
    main()
)