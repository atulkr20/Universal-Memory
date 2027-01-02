import json

from openai import OpenAI
from sqlalchemy import select

from universal_memory.config import settings
from universal_memory.models import Memory

JUDGE_PROMPT = """You compare an existing user memory with a new candidate memory.
Pick ONE action:
- "ignore": the new memory says the same thing as the existing memory (duplicate).
- "replace": the new memory updates or contradicts the existing memory.
- "add": the new memory is a different, separate fact worth keeping alongside the old one.

Return ONLY valid JSON: {"action": "add"} or {"action": "ignore"} or {"action": "replace"}
"""

def find_closest_memory(db, user_id, embedding, threshold=0.75):
    distance=Memory.embedding.cosine_distance(embedding)

    query = (
        select(Memory, distance.label("distance"))
        .where(
            Memory.user_id == user_id,
            Memory.status == "active",
            Memory.embedding.is_not(None),
        )
        .order_by(distance)
        .limit(1)
    )

    row = db.execute(query).first()
    if row is None:
        return None

    memory, dist = row
    score = 1.0 - float(dist)

    if score >= threshold:
        return memory
    return None


def judge_memory(existing_text, new_text, client=None):
    if client is None:
        if not settings.llm_api_key:
            raise RuntimeError("LLM_API_KEY is not configured in .env")
        client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )

    user_message = f"Existing memory: {existing_text}\nNew memory: {new_text}"

    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    raw_json = response.choices[0].message.content or "{}"
    data = json.loads(raw_json)
    action = data.get("action", "add")

    if action not in ("add", "ignore", "replace"):
        return "add"
    return action


def save_memory_with_dedup(
    db,
    user_id,
    content,
    category,
    embedding,
    source_message_id=None,
    llm_client=None,
    threshold=0.75,
):
    closest = find_closest_memory(db, user_id, embedding, threshold=threshold)

    if closest is None:
        action = "add"
    else:
        action = judge_memory(closest.content, content, client=llm_client)

    if action == "ignore":
        return "ignore", closest

    new_memory = Memory(
        user_id=user_id,
        content=content,
        category=category,
        embedding=embedding,
        source_message_id=source_message_id,
    )
    db.add(new_memory)
    db.flush()  # generates new_memory.id

    if action == "replace" and closest is not None:
        closest.status = "replaced"
        closest.superseded_by = new_memory.id

    return action, new_memory