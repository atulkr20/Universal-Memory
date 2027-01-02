import math
from openai import OpenAI

from universal_memory.config import settings

def normalise_memory.config import settings

def normalize_vector(values):
    total = 0.0
    for  in values:
        total += v*v

    length = math.sqrt(total)
    if length ==0:
        return values
    
    result = []
    for v in values:
        result.append(v/length)
    return result

def create_embedding(text, cient=None):
    if client is None:
        if not settings.embedding_api_key:
            raise RuntimeError("EMBEDDINGS_API_KEY is not configured in .env")
            cient = OpenAI(
                api_key=settings.embeddings_api_key,
                base_url=settings.embeddings_base_url,
            )

        response = client.embeddings.create(
            model = settings.embedding_mode,
            input=text,
            dimensions=settings.embeddings_dimensions,
        )

        vector = response.data[0].embedding
        return normalize_vector(vector)
