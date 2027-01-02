from openai import OpenAI
from pydantic import BaseModel

from universal_memory.config import settings

SYSTEM_PROMPT = """You extract durable, useful facts about the user from a chat transcript.
Extract ONLY long-term facts worth remembering across future conversations:
- preferences (tools, style, workflow)
- tech stack & skills
- projects they are building
- personal context, goals, or constraints

Do NOT extract one-off questions, greetings, or generic assistant explanations.
Write each fact as a short, standalone sentence.

Return ONLY valid JSON in this exact format:
{
  "memories": [
    {"content": "...", "category": "preference | tech | project | personal | goal | general"}
  ]
}
If there are no useful facts to remember, return {"memories": []}.
"""

class ExtractedMemory(BaseModel):
    content: str
    category: str = "general"

class ExtractionResult(BaseModel):
    memories: list[ExtractedMemory] = []

def format_transcript(messages: list[tuple[str, str]]) -> str:
    lines = [f"{role}: {text}" for role, text in messages]
    return "\n".join(lines)

def extract_memories(
    messages: list[tuple[str, str]],
    client: OpenAI | None = None,
) -> list[ExtractedMemory]:
    if not messages:
        return []

    if client is None:
        if not settings.llm_api_key:
            raise RuntimeError("LLM_API_KEY is not configured in .env")
        client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )

    transcript = format_transcript(messages)

    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
    )

    raw_json = response.choices[0].message.content or "{}"
    result = ExtractionResult.model_validate_json(raw_json)
    return result.memories