import json
import uuid
from universal_memory.embeddings import create_embedding
from universal_memory.schemas import (
    ContextMatch,
    ContextRequest,
    ImportSummary,
    MemoryCreate,
    MemoryRead,
    MemoryUpdate,
)

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from universal_memory.db import get_db
from universal_memory.extractor import extract_memories
from universal_memory.models import Conversation, Memory, Message
from universal_memory.parsers.chatgpt import parse_chatgpt_export
from universal_memory.schemas import ImportSummary, MemoryCreate, MemoryRead, MemoryUpdate

app = FastAPI(title="Universal Memory")


@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "ok"}

@app.post("/memories", response_model=MemoryRead, status_code=status.HTTP_201_CREATED)
def create_memory(payload: MemoryCreate, db: Session = Depends(get_db)):
    memory = Memory(
        user_id = payload.user_id,
        content=payload.content,
        category=payload.category,

    )
    db.add(memory)
    db.commit()
    db.refresh(memory)
    return memory

@app.get("/memories", response_model=list[MemoryRead])
def list_memories(
    user_id: str = "default",
    category: str | None = None,
    db: Session = Depends(get_db),
):
    query = select(Memory).where(
        Memory.user_id == user_id,
        Memory.status == "active",
    )
    if category is not None:
        query = query.where(Memory.category == category)

    query = query.order_by(Memory.created_at.desc())
    return db.scalars(query).all()

@app.get("/memories/{memory_id}", response_model=MemoryRead)
def get_memory(memory_id: uuid.UUID, db: Session = Depends(get_db)):
    memory = db.get(Memory, memory_id)
    if memory is None or memory.status == "deleted":
        raise HTTPException(status_code=404, detail="Memory not found")
    return memory


@app.patch("/memories/{memory_id}", response_model=MemoryRead)
def update_memory(
    memory_id: uuid.UUID,
    payload: MemoryUpdate,
    db: Session = Depends(get_db),
):
    memory = db.get(Memory, memory_id)
    if memory is None or memory.status == "deleted":
        raise HTTPException(status_code=404, detail="Memory not found")

    if payload.content is not None:
        memory.content = payload.content
    if payload.category is not None:
        memory.category = payload.category

    db.commit()
    db.refresh(memory)
    return memory


@app.delete("/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_memory(memory_id: uuid.UUID, db: Session = Depends(get_db)):
    memory = db.get(Memory, memory_id)
    if memory is None or memory.status == "deleted":
        raise HTTPException(status_code=404, detail="Memory not found")

    memory.status = "deleted"
    db.commit()

@app.post("/conversations/import", response_model=ImportSummary)
def import_conversations(
    file: UploadFile = File(...),
    source: str = "chatgpt",
    db: Session = Depends(get_db),
):
    if source != "chatgpt":
        raise HTTPException(
            status_code=400,
            detail="Unsupported source. Only 'chatgpt' is supported.",
        )

    try:
        raw_data = json.load(file.file)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON file")

    if not isinstance(raw_data, list):
        raise HTTPException(status_code=400, detail="Expected a JSON array of conversations")

    parsed = parse_chatgpt_export(raw_data)
    imported_conversations = 0
    skipped_conversations = 0
    imported_messages = 0

    for conv_data in parsed:
        existing = db.scalar(
            select(Conversation).where(
                Conversation.source == source,
                Conversation.external_id == conv_data.external_id,
            )
        )
        if existing is not None:
            skipped_conversations += 1
            continue

        conversation = Conversation(
            source=source,
            external_id=conv_data.external_id,
            title=conv_data.title,
        )
        db.add(conversation)
        db.flush()

        for msg_data in conv_data.messages:
            db.add(
                Message(
                    conversation_id=conversation.id,
                    role=msg_data.role,
                    text=msg_data.text,
                )
            )
            imported_messages += 1

        imported_conversations += 1

    db.commit()

    return ImportSummary(
        source=source,
        imported_conversations=imported_conversations,
        skipped_conversations=skipped_conversations,
        imported_messages=imported_messages,
    )


def get_llm_client():
    return None


@app.post("/conversations/{conversation_id}/extract", response_model=list[MemoryRead])
def extract_conversation_memories(
    conversation_id: uuid.UUID,
    user_id: str = "default",
    db: Session = Depends(get_db),
    llm_client=Depends(get_llm_client),
):
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    messages = db.scalars(
        select(Message).where(Message.conversation_id == conversation_id)
    ).all()

    transcript = [(m.role, m.text) for m in messages]

    try:
        extracted = extract_memories(transcript, client=llm_client)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    source_msg_id = messages[-1].id if messages else None
    created_memories: list[Memory] = []

    for item in extracted:
        memory = Memory(
            user_id=user_id,
            content=item.content,
            category=item.category,
            source_message_id=source_msg_id,
        )
        db.add(memory)
        created_memories.append(memory)

    db.commit()
    for memory in created_memories:
        db.refresh(memory)

    return created_memories

def get_embedding_client():
    return None


@app.post("/memories/{memory_id}/embed", response_model=MemoryRead)
def embed_memory(
    memory_id: uuid.UUID,
    db: Session = Depends(get_db),
    embedding_client=Depends(get_embedding_client),
):
    memory = db.get(Memory, memory_id)
    if memory is None or memory.status == "deleted":
        raise HTTPException(status_code=404, detail="Memory not found")

    try:
        memory.embedding = create_embedding(memory.content, client=embedding_client)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    db.commit()
    db.refresh(memory)
    return memory


@app.post("/context", response_model=list[ContextMatch])
def search_context(
    payload: ContextRequest,
    db: Session = Depends(get_db),
    embedding_client=Depends(get_embedding_client),
):
    try:
        query_vector = create_embedding(payload.query, client=embedding_client)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    distance = Memory.embedding.cosine_distance(query_vector)

    query = (
        select(Memory, distance.label("distance"))
        .where(
            Memory.user_id == payload.user_id,
            Memory.status == "active",
            Memory.embedding.is_not(None),
        )
        .order_by(distance)
        .limit(payload.top_k)
    )

    rows = db.execute(query).all()

    results = []
    for memory, dist in rows:
        score = round(1.0 - float(dist), 4)
        results.append(ContextMatch(memory=memory, score=score))

    return results