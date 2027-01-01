import io
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from universal_memory.db import engine, get_db
from universal_memory.main import app
from universal_memory.parsers.chatgpt import parse_chatgpt_export


@pytest.fixture
def client():
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")

    def override_get_db():
        yield session

    app.dependency_overrides[get_db] = override_get_db
    yield TestClient(app)

    app.dependency_overrides.clear()
    session.close()
    transaction.rollback()
    connection.close()


SAMPLE_EXPORT = [
    {
        "id": "conv-123",
        "title": "Learning FastAPI",
        "current_node": "node-3",
        "mapping": {
            "node-0": {
                "parent": None,
                "message": {"author": {"role": "system"}, "content": {"parts": ["You are helpful."]}},
            },
            "node-1": {
                "parent": "node-0",
                "message": {"author": {"role": "user"}, "content": {"parts": ["I use TypeScript."]}},
            },
            "node-old": {
                "parent": "node-1",
                "message": {"author": {"role": "assistant"}, "content": {"parts": ["Old regenerated reply"]}},
            },
            "node-3": {
                "parent": "node-1",
                "message": {
                    "author": {"role": "assistant"},
                    "content": {"parts": [{"type": "image"}, "Great, FastAPI feels similar to Express!"]},
                },
            },
        },
    }
]


def test_parse_chatgpt_export_follows_active_branch():
    parsed = parse_chatgpt_export(SAMPLE_EXPORT)
    assert len(parsed) == 1
    assert parsed[0].external_id == "conv-123"
    assert [m.role for m in parsed[0].messages] == ["user", "assistant"]
    assert parsed[0].messages[0].text == "I use TypeScript."
    assert parsed[0].messages[1].text == "Great, FastAPI feels similar to Express!"


def test_import_conversations_and_skip_duplicates(client: TestClient):
    payload = json.dumps(SAMPLE_EXPORT).encode("utf-8")

    res1 = client.post(
        "/conversations/import",
        files={"file": ("conversations.json", io.BytesIO(payload), "application/json")},
    )
    assert res1.status_code == 200
    assert res1.json() == {
        "source": "chatgpt",
        "imported_conversations": 1,
        "skipped_conversations": 0,
        "imported_messages": 2,
    }

    # Re-uploading the same file should skip the duplicate conversation
    res2 = client.post(
        "/conversations/import",
        files={"file": ("conversations.json", io.BytesIO(payload), "application/json")},
    )
    assert res2.status_code == 200
    assert res2.json() == {
        "source": "chatgpt",
        "imported_conversations": 0,
        "skipped_conversations": 1,
        "imported_messages": 0,
    }


def test_import_rejects_invalid_json(client: TestClient):
    res = client.post(
        "/conversations/import",
        files={"file": ("bad.json", io.BytesIO(b"not-json"), "application/json")},
    )
    assert res.status_code == 400