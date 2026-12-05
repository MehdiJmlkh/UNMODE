import json
from openai import OpenAI


def load_judge_prompt(path="prompts/judge_prompt.txt"):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def parse_judge_response(text: str) -> dict:
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines[0].strip().lower() in {"```json", "```"}:
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "error": "failed_to_parse",
            "raw_response": text,
        }


def validate_judge_result(result: dict) -> dict:
    if "error" in result:
        return result

    score_fields = [
        "quality"
    ]

    for field in score_fields:
        score = result.get(field)

        if not isinstance(score, int) or not 1 <= score <= 10:
            return {
                "error": f"invalid_score_{field}",
                "result": result,
            }

    return result


def evaluate_response(
    prompt: str,
    response: str,
    client: OpenAI,
    model: str,
    judge_prompt_path: str = "prompts/judge_prompt.txt",
) -> dict:

    system_prompt = load_judge_prompt(judge_prompt_path)

    user_message = f"""Prompt:
{prompt}

AI Response:
{response}
"""

    result = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_message,
            },
        ],
        max_tokens=2048,
    )

    judge_output = result.choices[0].message.content

    evaluation = parse_judge_response(judge_output)
    evaluation = validate_judge_result(evaluation)


    return evaluation