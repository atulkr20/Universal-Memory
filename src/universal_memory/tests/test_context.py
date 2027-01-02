from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from universal_memory.db import engine, get_db
from universal_memory.main import app, get_embedding_client
from universal_memory.models import Memory


def make_vector(index):
    # 1536-dim vector with 1.0 at one slot and 0.0 everywhere else
    vec = [0.0] * 1536
    vec[index] = 1.0
    return vec


class FakeEmbeddings:
    def create(self, model, input, dimensions):
        if "fastapi" in input.lower() or "backend" in input.lower():
            vec = make_vector(0)
        else:
            vec = make_vector(1)

        return SimpleNamespace(data=[SimpleNamespace(embedding=vec)])


@pytest.fixture
def db_session():
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


def test_embed_memory_and_search_context(db_session):
    mem_tech = Memory(user_id="default", content="Uses FastAPI", category="tech")
    mem_food = Memory(user_id="default", content="Likes pizza", category="personal")
    db_session.add(mem_tech)
    db_session.add(mem_food)
    db_session.commit()

    fake_client = SimpleNamespace(embeddings=FakeEmbeddings())

    def override_db():
        yield db_session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedding_client] = lambda: fake_client
    client = TestClient(app)

    # Embed both memories
    r1 = client.post(f"/memories/{mem_tech.id}/embed")
    r2 = client.post(f"/memories/{mem_food.id}/embed")
    assert r1.status_code == 200
    assert r2.status_code == 200

    # Search for backend -> should rank "Uses FastAPI" first with score 1.0
    search = client.post("/context", json={"query": "backend", "top_k": 2})
    app.dependency_overrides.clear()

    assert search.status_code == 200
    results = search.json()
    assert len(results) == 2
    assert results[0]["memory"]["content"] == "Uses FastAPI"
    assert results[0]["score"] == 1.0
    assert results[1]["memory"]["content"] == "Likes pizza"
    assert results[1]["score"] == 0.0