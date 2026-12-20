import asyncio
from collections.abc import Sequence
from pathlib import Path

from helpers import Reply, call, says, tool_text

from rewind.agents import MESSAGE_PREFIX, USER_STOPPED_MAIN, USER_STOPPED_NESTED, AgentStatus
from rewind.config import ModelProfile
from rewind.engine import Engine, EngineConfig
from rewind.messages import AssistantMessage, Message, ToolMessage, UserMessage, joined_text
from rewind.provider import Completion, CompletionRequest, DeltaListener, Provider
from rewind.session import Session
from rewind.tools import ToolSet

TOOLS = ("bash", "agent", "agents")


class Router:
    """Scripted replies per agent, picked by the task (first user message).

    A reply of None holds that request until ``release`` is set for the task.
    """

    def __init__(self, scripts: dict[str, Sequence[Reply | None]]) -> None:
        self.scripts = {task: list(replies) for task, replies in scripts.items()}
        self.requests: list[tuple[str, CompletionRequest]] = []
        self.release: dict[str, asyncio.Event] = {}
        self.order: list[str] = []

    async def complete(
        self, request: CompletionRequest, on_delta: DeltaListener | None = None
    ) -> Completion:
        task = _task(request.messages)
        self.requests.append((task, request))
        await asyncio.sleep(0)  # let other agents run, as a real request would
        reply = self.scripts[task].pop(0)
        if reply is None:
            event = self.release.setdefault(task, asyncio.Event())
            await event.wait()
            event.clear()
            reply = self.scripts[task].pop(0)
        self.order.append(task)
        assert reply is not None, f"{task}: two holds in a row"
        return Completion(reply if isinstance(reply, AssistantMessage) else reply())

    async def aclose(self) -> None:
        pass


def _task(messages: Sequence[Message]) -> str:
    first = next(m for m in messages if isinstance(m, UserMessage))
    return joined_text(first.content)


def engine_for(tmp_path: Path, router: Router, tools: Sequence[str] = TOOLS) -> Engine:
    def factory(_: ModelProfile) -> Provider:
        return router

    return Engine(
        EngineConfig(
            model=ModelProfile("main", "http://unused", "fake"),
            cwd=tmp_path,
            home=tmp_path / ".home",
            reflect=False,
            memory="off",
            skills="off",
        ),
        session=Session(),
        tools=ToolSet.from_registry(tools),
        provider_factory=factory,
    )


def results(engine: Engine) -> list[str]:
    return [tool_text(m) for m in engine.session.messages() if isinstance(m, ToolMessage)]


def test_parallel_sub_agents_run_at_once(tmp_path: Path) -> None:
    router = Router(
        {
            "main": [says(call("agent", prompt="A"), call("agent", prompt="B")), says(text="ok")],
            "A": [says(call("bash", command="true")), says(text="a done")],
            "B": [says(text="b done")],
        }
    )
    engine = engine_for(tmp_path, router)
    asyncio.run(engine.run("main"))
    first_a, first_b = router.order.index("A"), router.order.index("B")
    assert first_b < len(router.order) - 2  # B answered before A's second request finished
    assert first_a < router.order.index("main", 1) and first_b < router.order.index("main", 1)
    a, b = results(engine)
    assert "a done" in a and "b done" in b and "Sub-agent a1 finished" in a


def test_background_result_wakes_the_idle_main_agent(tmp_path: Path) -> None:
    router = Router(
        {
            "main": [
                says(call("agent", prompt="slow", wait=False)),
                says(text="started it"),
                says(text="it said hi"),
            ],
            "slow": [None, says(text="hi")],
        }
    )
    engine = engine_for(tmp_path, router)

    async def go() -> None:
        reply = await engine.run("main")
        assert reply.content == "started it"
        assert not engine.has_notes()
        router.release["slow"].set()
        (agent,) = engine.agents.children(None)
        await engine.agents.wait([agent])
        assert engine.has_notes()
        woken = await engine.run_notes()
        assert woken is not None and woken.content == "it said hi"
        assert agent.ingested

    asyncio.run(go())
    note = engine.session.messages()[-2]
    assert isinstance(note, UserMessage) and "Sub-agent a1 finished" in joined_text(note.content)


def test_user_stop_reports_that_the_user_stopped_it(tmp_path: Path) -> None:
    router = Router(
        {
            "main": [says(call("agent", prompt="stuck", wait=False)), says(text="ok")],
            "stuck": [says(call("bash", command="true")), None],
        }
    )
    engine = engine_for(tmp_path, router)

    async def go() -> None:
        await engine.run("main")
        (agent,) = engine.agents.children(None)
        while len([t for t, _ in router.requests if t == "stuck"]) < 2:
            await asyncio.sleep(0)
        await engine.agents.stop(agent, by="user")
        assert agent.status == "stopped"
        assert "stopped by the user" in agent.result and "Tool calls made: 1" in agent.result
        assert agent.result.endswith(USER_STOPPED_MAIN)
        assert engine.has_notes()

    asyncio.run(go())


def test_interrupt_then_message_resumes_with_its_context(tmp_path: Path) -> None:
    router = Router(
        {
            "main": [says(call("agent", prompt="work", wait=False)), says(text="ok")],
            "work": [None, says(text="done, as told")],
        }
    )
    engine = engine_for(tmp_path, router)
    statuses: list[str] = []
    engine.agents.subscribe(
        lambda e: statuses.append(e.agent.status) if isinstance(e, AgentStatus) else None
    )

    async def go() -> None:
        await engine.run("main")
        (agent,) = engine.agents.children(None)
        while "work" not in router.release:  # its first request is being held
            await asyncio.sleep(0)
        engine.agents.interrupt(agent)
        while agent.status != "interrupted":
            await asyncio.sleep(0)
        router.scripts["work"].insert(0, says(text="done, as told"))
        engine.agents.message(agent, "use the short version")
        await engine.agents.wait([agent])
        assert agent.status == "done" and "done, as told" in agent.result
        told = [
            joined_text(m.content)
            for m in router.requests[-1][1].messages
            if isinstance(m, UserMessage)
        ]
        assert told[-1] == f"{MESSAGE_PREFIX}\nuse the short version"

    asyncio.run(go())
    assert statuses[:3] == ["interrupted", "running", "done"]


def test_pause_holds_before_the_next_request(tmp_path: Path) -> None:
    router = Router(
        {
            "main": [says(call("agent", prompt="p", wait=False)), says(text="ok")],
            "p": [None, says(call("bash", command="true")), says(text="finished")],
        }
    )
    engine = engine_for(tmp_path, router)

    async def go() -> None:
        await engine.run("main")
        (agent,) = engine.agents.children(None)
        while not any(t == "p" for t, _ in router.requests):
            await asyncio.sleep(0)
        engine.agents.pause(agent)
        router.release["p"].set()
        for _ in range(20):
            await asyncio.sleep(0)
        assert agent.status == "paused"
        assert len([t for t, _ in router.requests if t == "p"]) == 1  # held before its 2nd
        engine.agents.resume(agent)
        await engine.agents.wait([agent])
        assert agent.status == "done"

    asyncio.run(go())


def test_kill_and_wait_through_the_agents_tool(tmp_path: Path) -> None:
    router = Router(
        {
            "main": [
                says(call("agent", prompt="k", wait=False), call("agent", prompt="w", wait=False)),
                says(call("agents", action="kill", id="a1")),
                says(call("agents", action="wait", id="all")),
                says(text="all done"),
            ],
            "k": [None],
            "w": [says(text="w result")],
        }
    )
    engine = engine_for(tmp_path, router)
    asyncio.run(engine.run("main"))
    texts = results(engine)
    assert "stopped by you" in texts[2] and USER_STOPPED_MAIN not in texts[2]
    notes = [
        joined_text(m.content) for m in engine.session.messages() if isinstance(m, UserMessage)
    ]
    assert any("w result" in n for n in notes) or "w result" in texts[3]
    assert all(a.ingested for a in engine.agents.agents.values())


def test_nested_sub_agents_wait_for_their_own(tmp_path: Path) -> None:
    router = Router(
        {
            "main": [says(call("agent", prompt="parent")), says(text="main done")],
            "parent": [
                says(call("agent", prompt="child", wait=False)),
                says(text="waiting on my child"),
                says(text="parent done with child's help"),
            ],
            "child": [says(text="child result")],
        }
    )
    engine = engine_for(tmp_path, router)
    asyncio.run(engine.run("main"))
    assert "parent done with child's help" in results(engine)[0]
    child = engine.agents.agents["a2"]
    assert child.parent == "a1" and child.ingested


def test_user_stop_of_a_nested_agent_tells_its_parent_to_report_it(tmp_path: Path) -> None:
    router = Router(
        {
            "main": [says(call("agent", prompt="parent")), says(text="main done")],
            "parent": [
                says(call("agent", prompt="child", wait=False)),
                says(text="waiting on my child"),
                says(text="the user stopped my child"),
            ],
            "child": [None],
        }
    )
    engine = engine_for(tmp_path, router)

    async def go() -> None:
        run = asyncio.create_task(engine.run("main"))
        while "a2" not in engine.agents.agents or "child" not in router.release:
            await asyncio.sleep(0)
        child = await engine.agents.stop(engine.agents.agents["a2"], by="user")
        assert child.result.endswith(USER_STOPPED_NESTED)
        await run

    asyncio.run(go())
    assert "the user stopped my child" in results(engine)[0]


def test_web_stop_wakes_main_with_the_users_stop(tmp_path: Path) -> None:
    from rewind.config import Settings
    from rewind.messages import UserMessage as User
    from rewind.web.server import ChatManager, ServerConfig

    router = Router(
        {
            "main": [
                says(call("agent", prompt="long job", wait=False)),
                says(text="started"),
                says(text="noted: you stopped it"),
            ],
            "long job": [None],
        }
    )
    profile = ModelProfile("main", "http://unused", "fake")

    def factory(_: ModelProfile) -> Provider:
        return router

    manager = ChatManager(
        ServerConfig(
            settings=Settings(profiles={"main": profile}, data_dir=tmp_path / "data"),
            default_cwd=tmp_path,
            model=profile,
            provider_factory=factory,
        )
    )

    async def go() -> None:
        info = manager.store.create(tmp_path, memory="off", skills="off", check=False)
        chat = await manager.open(info.id)
        events: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        chat.queues.add(events)
        await manager.send(chat, User.of("main"))
        assert chat.task is not None
        await chat.task
        assert [a["id"] for a in chat.snapshot()["agents"]] == ["a1"]
        first = chat.task
        await chat.engine.agents.stop(chat.engine.agents.agents["a1"], by="user")
        for _ in range(50):  # the wake turn starts on the loop's next pass
            await asyncio.sleep(0)
            if chat.task is not first:
                break
        assert chat.task is not first
        await chat.task
        seen: list[object] = []
        while not events.empty():
            seen.append(events.get_nowait()["type"])
        assert "agent_started" in seen and "agent_ingested" in seen
        last = chat.session.messages()
        note = last[-2]
        assert isinstance(note, User) and "stopped by the user" in joined_text(note.content)
        assert USER_STOPPED_MAIN in joined_text(note.content)
        assert (
            isinstance(last[-1], AssistantMessage) and last[-1].content == "noted: you stopped it"
        )
        assert chat.snapshot()["agents"] == []
        await manager.close_all()

    asyncio.run(go())


def test_sub_agents_get_the_rewind_brief_but_not_the_check(tmp_path: Path) -> None:
    from rewind import prompts

    router = Router({"child task": [says(text="done")]})
    engine = engine_for(tmp_path, router, (*TOOLS, "rewind"))
    assert engine.tools.get("rewind_turn") is not None  # rewind brings its helpers

    async def go() -> None:
        agent = engine.start_agent("child task", background=True)
        child = agent.engine
        assert child.tools.get("rewind") is not None
        assert child.tools.get("rewind_points") is not None
        assert child.tools.get("rewind_turn") is None
        assert child.system_prompt.startswith(prompts.SUB_REWIND.split("\n")[0])
        assert "You are a sub-agent of Rewind." in child.system_prompt
        await engine.agents.wait([agent])
        await engine.aclose()

    asyncio.run(go())
