import uuid
from fastapi import Depends, FastAPI, HTTPException, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from universal_memory.db import get_db
from universal_memory.models import Memory
from universal_memory.schemas import MemoryCreate, MemoryRead, MemoryUpdate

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
