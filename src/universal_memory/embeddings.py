import math

from openai import OpenAI

from universal_memory.config import settings


def normalize_vector(values):
    total = 0.0
    for v in values:
        total += v * v

    length = math.sqrt(total)
    if length == 0:
        return values

    result = []
    for v in values:
        result.append(v / length)
    return result


def create_embedding(text, client=None):
    if client is None:
        if not settings.embedding_api_key:
            raise RuntimeError("EMBEDDING_API_KEY is not configured in .env")
        client = OpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
        )

    response = client.embeddings.create(
        model=settings.embedding_model,
        input=text,
        dimensions=settings.embedding_dimensions,
    )

    vector = response.data[0].embedding
    return normalize_vector(vector)
