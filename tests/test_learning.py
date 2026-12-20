# Starlette's TestClient is untyped with the httpx backend.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from helpers import FakeProvider, call, make_engine, says, tool_text
from starlette.testclient import TestClient
from test_web import config

from rewind.engine import Learned, Review
from rewind.learning import CHAR_LIMIT, LearningError, MemoryStore, SkillStore
from rewind.messages import SystemMessage, ToolMessage, UserMessage, joined_text
from rewind.web.server import create_app

LEARNING = ("bash", "rewind", "memory", "skill_view", "skill_manage")


def test_memory_add_replace_remove_and_cap(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "home", tmp_path)
    store.add("user", "Prefers  terse\nreplies.")
    store.add("user", "Uses fish shell.")
    assert store.entries("user") == ["Prefers terse replies.", "Uses fish shell."]
    with pytest.raises(LearningError, match="already"):
        store.add("user", "Uses fish shell.")
    store.replace("user", "fish", "Uses fish; zsh for scripts.")
    with pytest.raises(LearningError, match="no entry"):
        store.remove("user", "bash")
    store.remove("user", "terse")
    assert store.entries("user") == ["Uses fish; zsh for scripts."]
    with pytest.raises(LearningError, match="full"):
        store.add("feedback", "x" * CHAR_LIMIT)


def test_project_memory_is_per_folder_on_this_machine(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    MemoryStore(home, tmp_path / "a").add("project", "Uses uv.")
    assert MemoryStore(home, tmp_path / "b").entries("project") == []
    assert MemoryStore(home, tmp_path / "a").entries("project") == ["Uses uv."]
    assert MemoryStore(home, tmp_path / "a").path("project").is_relative_to(home / "memory")


def test_prompt_sections_follow_the_mode(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path, tmp_path)
    memory.add("environment", "llama-swap on :8080 {not a format field}")
    assert memory.prompt_section("off") == ""
    assert "{not a format field}" in memory.prompt_section("use")
    assert "memory(" not in memory.prompt_section("use")
    assert "memory(" in memory.prompt_section("learn")
    skills = SkillStore(tmp_path)
    skills.create("pdf-export", "Exporting PDFs", "1. Use pandoc.")
    assert "- pdf-export: Exporting PDFs" in skills.prompt_section("use")
    assert "skill_manage" not in skills.prompt_section("use")
    assert skills.prompt_section("off") == ""


def test_skill_files(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)
    store.create("deploy-site", "Deploying the site", "Run make deploy.")
    with pytest.raises(LearningError, match="exists"):
        store.create("deploy-site", "again", "")
    store.patch("deploy-site", "make deploy", "make deploy ENV=prod")
    store.write_file("deploy-site", "scripts/check.sh", "echo ok\n")
    text = store.view("deploy-site")
    assert "make deploy ENV=prod" in text and "scripts/check.sh" in text
    for bad in ("../x.md", "/etc/passwd", "other/x.md"):
        with pytest.raises(LearningError):
            store.write_file("deploy-site", bad, "")
    with pytest.raises(LearningError):
        store.create("Bad Name", "x", "y")
    store.delete("deploy-site")
    assert store.list() == []


def test_modes_hide_tools(tmp_path: Path) -> None:
    engine, _ = make_engine(tmp_path, [], tools=LEARNING, memory="learn", skills="learn")
    names = [s.name for s in engine.schemas()]
    assert {"memory", "skill_view", "skill_manage"} <= set(names)
    engine.set_modes(memory="use", skills="use")
    names = [s.name for s in engine.schemas()]
    assert "memory" not in names and "skill_manage" not in names and "skill_view" in names
    engine.set_modes(memory="off", skills="off")
    names = [s.name for s in engine.schemas()]
    assert not {"memory", "skill_view", "skill_manage"} & set(names)
    assert "Memory" not in engine.system_prompt


def test_hidden_tool_calls_fail_like_unknown_tools(tmp_path: Path) -> None:
    memory = call("memory", action="add", category="user", text="x")
    engine, _ = make_engine(tmp_path, [says(memory), says(text="ok")], tools=LEARNING, memory="use")
    asyncio.run(engine.run("hi"))
    result = next(m for m in engine.session.messages() if isinstance(m, ToolMessage))
    assert result.is_error and "Unknown tool 'memory'" in tool_text(result)
    assert MemoryStore(engine.config.home, tmp_path).entries("user") == []


def test_system_prompt_is_a_snapshot(tmp_path: Path) -> None:
    home = tmp_path / ".home"
    MemoryStore(home, tmp_path).add("user", "Name is Sam.")
    remember = call("memory", action="add", category="user", text="Likes tea.")
    engine, provider = make_engine(
        tmp_path, [says(remember), says(text="noted")], tools=LEARNING, memory="learn"
    )
    events: list[object] = []
    engine.subscribe(events.append)
    asyncio.run(engine.run("I like tea"))
    prompts = [r.messages[0] for r in provider.requests]
    assert all(isinstance(p, SystemMessage) and "Name is Sam." in p.content for p in prompts)
    assert all("Likes tea." not in p.content for p in prompts if isinstance(p, SystemMessage))
    assert Learned("memory", "memory add (user): Likes tea.") in events
    engine.set_modes(memory="learn")
    assert "Likes tea." in engine.system_prompt


def test_memory_review_runs_on_a_fork(tmp_path: Path) -> None:
    saves = call("memory", action="add", category="user", text="Prefers metric units.")
    sneaky = call("bash", command="touch should-not-exist")
    engine, provider = make_engine(
        tmp_path,
        [says(text="20 km"), says(saves, sneaky), says(text="nothing")],
        tools=LEARNING,
        memory="learn",
        skills="learn",
        memory_review_turns=1,
        skill_review_calls=0,
    )
    events: list[object] = []
    engine.subscribe(events.append)

    async def go() -> None:
        await engine.run("How far is 12 miles? I always want metric.")
        await engine.settle()

    asyncio.run(go())
    assert [type(m).__name__ for m in engine.session.messages()] == [
        "UserMessage",
        "AssistantMessage",
    ]
    main, review = provider.requests[0], provider.requests[1]
    assert review.messages[0] == main.messages[0]  # same system prompt
    assert review.tools == main.tools  # same schema, for the prompt cache
    last = review.messages[-1]
    assert isinstance(last, UserMessage)
    assert "Memory:" in joined_text(last.content) and "Skills:" not in joined_text(last.content)
    results = [m for m in provider.requests[2].messages if isinstance(m, ToolMessage)]
    assert "Not available here" in tool_text(results[1])
    assert not (tmp_path / "should-not-exist").exists()
    assert MemoryStore(engine.config.home, tmp_path).entries("user") == ["Prefers metric units."]
    assert events[-1] == Review("done", ("memory add (user): Prefers metric units.",))


def test_skill_review_counts_tool_calls_across_turns(tmp_path: Path) -> None:
    two = says(call("bash", command="true"), call("bash", command="true"))
    engine, provider = make_engine(
        tmp_path,
        [two, says(text="a"), two, says(text="b"), says(text="nothing")],
        tools=LEARNING,
        memory="learn",
        skills="learn",
        memory_review_turns=0,
        skill_review_calls=3,
    )

    async def go() -> None:
        await engine.run("one")
        await engine.settle()
        assert len(provider.requests) == 2  # two calls so far: not due
        await engine.run("two")
        await engine.settle()

    asyncio.run(go())
    review = provider.requests[-1].messages[-1]
    assert isinstance(review, UserMessage) and "Skills:" in joined_text(review.content)
    assert "Memory:" not in joined_text(review.content)


def test_no_review_in_use_mode(tmp_path: Path) -> None:
    engine, provider = make_engine(
        tmp_path, [says(text="a")], tools=LEARNING, memory="use", memory_review_turns=1
    )

    async def go() -> None:
        await engine.run("hi")
        await engine.settle()

    asyncio.run(go())
    assert len(provider.requests) == 1


def test_web_modes_per_chat(tmp_path: Path) -> None:
    app = create_app(config(tmp_path, FakeProvider([says(text="hi")])))
    with TestClient(app) as client:
        chat = client.post("/api/sessions", json={"memory": "use", "skills": "off"}).json()
        assert (chat["memory"], chat["skills"]) == ("use", "off")
        client.post(f"/api/sessions/{chat['id']}/messages", json={"text": "hello"})
        patched = client.patch(f"/api/sessions/{chat['id']}", json={"skills": "learn"}).json()
        assert (patched["memory"], patched["skills"]) == ("use", "learn")
        engine = app.state.manager.chats[chat["id"]].engine
        assert (engine.config.memory, engine.config.skills) == ("use", "learn")
        assert client.patch(f"/api/sessions/{chat['id']}", json={"memory": "on"}).status_code == 400
        meta = tmp_path / "data" / "sessions" / f"{chat['id']}.meta.json"
        assert json.loads(meta.read_text())["skills"] == "learn"


def test_leaving_learn_stops_a_running_review(tmp_path: Path) -> None:
    engine, provider = make_engine(
        tmp_path, [says(text="a")], tools=LEARNING, memory="learn", memory_review_turns=1
    )
    gate = asyncio.Event()
    complete = provider.complete

    async def slow(request: Any, on_delta: Any = None) -> Any:
        if len(provider.requests) == 1:
            provider.requests.append(request)
            await gate.wait()  # the review's request never returns on its own
        return await complete(request, on_delta)

    provider.complete = slow  # type: ignore[method-assign]
    events: list[object] = []
    engine.subscribe(events.append)

    async def go() -> None:
        await engine.run("hi")
        await asyncio.sleep(0)
        assert engine.reviewing
        engine.set_modes(memory="use")
        await engine.settle()

    asyncio.run(go())
    assert not engine.reviewing
    assert [e.state for e in events if isinstance(e, Review)] == ["started", "cancelled"]


def test_thinking_level_is_sent_as_reasoning_effort(tmp_path: Path) -> None:
    engine, provider = make_engine(tmp_path, [says(text="a"), says(text="b")])
    asyncio.run(engine.run("hi"))
    assert "reasoning_effort" not in provider.requests[-1].params
    engine.set_model(profile=replace(engine.config.model, model="other-model"), thinking="high")
    asyncio.run(engine.run("again"))
    assert provider.requests[-1].params["reasoning_effort"] == "high"
    assert provider.requests[-1].model == "other-model"


def test_web_model_and_thinking_per_chat(tmp_path: Path) -> None:
    app = create_app(config(tmp_path, FakeProvider([says(text="hi")])))
    with TestClient(app) as client:
        models = client.get("/api/models").json()
        assert models["models"] == [] and "error" in models  # the test endpoint isn't real
        chat = client.post("/api/sessions", json={"model": "m-1", "thinking": "low"}).json()
        client.post(f"/api/sessions/{chat['id']}/messages", json={"text": "hello"})
        engine = app.state.manager.chats[chat["id"]].engine
        assert (engine.config.model.model, engine.config.thinking) == ("m-1", "low")
        client.patch(f"/api/sessions/{chat['id']}", json={"model": "m-2", "thinking": "max"})
        assert (engine.config.model.model, engine.config.thinking) == ("m-2", "max")
        client.patch(f"/api/sessions/{chat['id']}", json={"model": ""})
        assert engine.config.model.model == "fake"  # back to the default
        bad = client.patch(f"/api/sessions/{chat['id']}", json={"thinking": "lots"})
        assert bad.status_code == 400
