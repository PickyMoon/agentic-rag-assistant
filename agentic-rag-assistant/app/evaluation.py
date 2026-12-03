import json

from pydantic import BaseModel

from app.llm import client
from app.config import DEEPSEEK_MODEL


class AnswerEvaluation(BaseModel):
    correctness: float
    groundedness: float
    citation_quality: float
    reason: str


async def evaluate_answer(
    question: str,
    context: str,
    answer: str,
) -> AnswerEvaluation:

    system_prompt = (
        "You are an evaluation judge for a RAG system. "
        "Evaluate the generated answer using only the question, "
        "retrieved context, and answer provided to you. "

        "Score each metric from 0.0 to 1.0. "

        "correctness measures whether the answer correctly answers "
        "the user's question. "

        "groundedness measures whether factual claims in the answer "
        "are supported by the retrieved context. Penalize unsupported "
        "inferences or invented facts. "

        "citation_quality measures whether citations are present when "
        "needed and whether they refer to the provided context sources. "

        "Return valid JSON only. "
        "Do not include markdown. "

        "The JSON must contain exactly these fields: "
        "correctness, groundedness, citation_quality, reason."
    )

    user_prompt = (
        f"Question:\n"
        f"{question}\n\n"
        f"Retrieved Context:\n"
        f"{context}\n\n"
        f"Generated Answer:\n"
        f"{answer}"
    )

    response = await client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        temperature=0.0,
    )

    content = (
        response
        .choices[0]
        .message
        .content
        or ""
    )

    data = json.loads(
        content
    )

    return AnswerEvaluation(
        **data
    )