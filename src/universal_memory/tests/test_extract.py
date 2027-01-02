import json
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from universal_memory.db import engine, get_db
from universal_memory.extractor import extract_memories
from universal_memory.main import app, get_llm_client
from universal_memory.models import Conversation, Message


class FakeCompletions:
    def __init__(self, payload: dict):
        self.payload = payload

    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(self.payload))
                )
            ]
        )


def make_fake_client(payload: dict):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions(payload))
    )


@pytest.fixture
def db_session():
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


def test_extract_memories_parses_llm_json():
    fake_client = make_fake_client(
        {
            "memories": [
                {"content": "Knows TypeScript and Node.js", "category": "tech"},
                {"content": "Learning Python with FastAPI", "category": "goal"},
            ]
        }
    )

    result = extract_memories(
        [("user", "I know TypeScript and I am learning FastAPI.")],
        client=fake_client,
    )

    assert len(result) == 2
    assert result[0].content == "Knows TypeScript and Node.js"
    assert result[0].category == "tech"


def test_extract_endpoint_saves_memories_to_db(db_session: Session):
    conv = Conversation(source="chatgpt", external_id="conv-extract-1", title="Backend")
    db_session.add(conv)
    db_session.flush()
    db_session.add(Message(conversation_id=conv.id, role="user", text="I prefer PostgreSQL."))
    db_session.commit()

    fake_client = make_fake_client(
        {"memories": [{"content": "Prefers PostgreSQL", "category": "preference"}]}
    )

    app.dependency_overrides[get_db] = lambda: (yield db_session)
    app.dependency_overrides[get_llm_client] = lambda: fake_client
    client = TestClient(app)

    res = client.post(f"/conversations/{conv.id}/extract")
    app.dependency_overrides.clear()

    assert res.status_code == 200
    data = res.json()
    assert len(data) == 1
    assert data[0]["content"] == "Prefers PostgreSQL"
    assert data[0]["category"] == "preference"


def test_extract_endpoint_returns_404_for_missing_conversation(db_session: Session):
    app.dependency_overrides[get_db] = lambda: (yield db_session)
    client = TestClient(app)

    res = client.post(f"/conversations/{uuid.uuid4()}/extract")
    app.dependency_overrides.clear()

    assert res.status_code == 404