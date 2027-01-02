import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

class MemoryCreate(BaseModel):
    content: str = Field(min_length=1)
    category: str = "general"
    user_id: str = "default"


class MemoryUpdate(BaseModel):
    content: str | None = Field(default=None, min_length=1)
    category: str | None = None

class MemoryRead(BaseModel):
    id: uuid.UUID
    user_id: str
    content: str
    category: str
    status: str
    superseded_by: uuid.UUID | None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)

class ImportSummary(BaseModel):
    source: str
    imported_conversations: int
    skipped_conversations: int
    imported_messages: int

class ContextRequest(BaseModel):
    query: str = Field(min_length=1)
    user_id: str = "default"
    top_k: int = Field(default=5, ge=1, le=20)


class ContextMatch(BaseModel):
    memory: MemoryRead
    score: float