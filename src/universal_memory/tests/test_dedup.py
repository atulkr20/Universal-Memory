import json
from types import SimpleNamespace

import pytest
from sqlalchemy.orm import Session

from universal_memory.db import engine
from universal_memory.dedup import save_memory_with_dedup


def make_vector(index):
    vec = [0.0] * 1536
    vec[index] = 1.0
    return vec


class FakeJudgeCompletions:
    def __init__(self, action):
        self.action = action

    def create(self, **kwargs):
        text = json.dumps({"action": self.action})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
        )


def make_fake_llm(action):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=FakeJudgeCompletions(action))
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


def test_dedup_adds_when_no_similar_memory(db_session):
    action, mem = save_memory_with_dedup(
        db_session,
        user_id="default",
        content="Uses FastAPI",
        category="tech",
        embedding=make_vector(0),
        llm_client=make_fake_llm("ignore"),  # should NOT even be called
    )
    assert action == "add"
    assert mem.status == "active"


def test_dedup_ignores_duplicate_memory(db_session):
    _, first = save_memory_with_dedup(
        db_session,
        user_id="default",
        content="Lives in Bangalore",
        category="personal",
        embedding=make_vector(1),
    )

    action, returned = save_memory_with_dedup(
        db_session,
        user_id="default",
        content="Currently lives in Bangalore",
        category="personal",
        embedding=make_vector(1),
        llm_client=make_fake_llm("ignore"),
    )

    assert action == "ignore"
    assert returned.id == first.id


def test_dedup_replaces_conflicting_memory(db_session):
    _, old_mem = save_memory_with_dedup(
        db_session,
        user_id="default",
        content="Lives in Delhi",
        category="personal",
        embedding=make_vector(2),
    )

    action, new_mem = save_memory_with_dedup(
        db_session,
        user_id="default",
        content="Moved to Bangalore",
        category="personal",
        embedding=make_vector(2),
        llm_client=make_fake_llm("replace"),
    )

    assert action == "replace"
    assert new_mem.status == "active"
    assert old_mem.status == "replaced"
    assert old_mem.superseded_by == new_mem.id