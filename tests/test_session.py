from pathlib import Path

import pytest

from rewind.messages import AssistantMessage, UserMessage
from rewind.session import Session


def test_cut_replaces_tail_and_log_keeps_everything(tmp_path: Path) -> None:
    session = Session(tmp_path / "s.jsonl")
    first = session.append(UserMessage.of("hi"))
    second = session.append(AssistantMessage(content="one"))
    session.append(AssistantMessage(content="two"))
    session.cut(second.id, [AssistantMessage(content="summary")], reason="test")

    assert [m.content for m in session.messages() if isinstance(m, AssistantMessage)] == ["summary"]
    assert session.view[0].id == first.id
    assert len(session.entries) == 4  # 3 messages + 1 cut

    reloaded = Session.load(tmp_path / "s.jsonl")
    assert reloaded.messages() == session.messages()
    assert [e.id for e in reloaded.view] == [e.id for e in session.view]


def test_cut_can_keep_entries_with_their_ids() -> None:
    session = Session()
    session.append(UserMessage.of("hi"))
    drop = session.append(AssistantMessage(content="drop"))
    keep = session.append(AssistantMessage(content="keep"))
    session.cut(drop.id, [keep], reason="test")
    assert [e.id for e in session.view][1:] == [keep.id]


def test_cut_rejects_unknown_and_duplicate_ids() -> None:
    session = Session()
    first = session.append(UserMessage.of("hi"))
    second = session.append(AssistantMessage(content="x"))
    with pytest.raises(KeyError):
        session.cut("nope", [], reason="test")
    with pytest.raises(ValueError):
        session.cut(second.id, [first], reason="test")
