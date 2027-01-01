import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from universal_memory.db import engine, get_db
from universal_memory.main import app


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


def test_health(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_and_get_memory(client: TestClient):
    create_res = client.post(
        "/memories",
        json={"content": "I prefer TypeScript over JavaScript", "category": "preference"},
    )
    assert create_res.status_code == 201
    created = create_res.json()
    assert created["content"] == "I prefer TypeScript over JavaScript"
    assert created["category"] == "preference"
    assert created["status"] == "active"

    get_res = client.get(f"/memories/{created['id']}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == created["id"]


def test_list_memories_filters_by_category(client: TestClient):
    client.post("/memories", json={"content": "Lives in Bangalore", "category": "profile"})
    client.post("/memories", json={"content": "Uses FastAPI", "category": "tech"})

    res = client.get("/memories", params={"category": "tech"})
    assert res.status_code == 200
    items = res.json()
    assert len(items) == 1
    assert items[0]["content"] == "Uses FastAPI"


def test_update_and_soft_delete_memory(client: TestClient):
    created = client.post(
        "/memories",
        json={"content": "Likes dark mode", "category": "preference"},
    ).json()
    memory_id = created["id"]

    patch_res = client.patch(
        f"/memories/{memory_id}",
        json={"content": "Strongly prefers dark mode"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["content"] == "Strongly prefers dark mode"

    delete_res = client.delete(f"/memories/{memory_id}")
    assert delete_res.status_code == 204

    get_after_delete = client.get(f"/memories/{memory_id}")
    assert get_after_delete.status_code == 404