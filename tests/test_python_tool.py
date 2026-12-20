import asyncio
import sys
from pathlib import Path

from helpers import call, make_engine, says, tool_text

from rewind.tools.python import Python


def test_python_state_persists_and_fresh_resets(tmp_path: Path) -> None:
    py = sys.executable
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("python", code="import os\nx = 41", interpreter=py)),
            says(call("python", code="print('hi')\nos.system('echo from-child')\nx + 1")),
            says(call("python", code="1/0")),
            says(call("python", code="x", fresh=True)),
            says(text="ok"),
        ],
        tools=("python",),
    )

    async def go() -> list[str]:
        try:
            await engine.run("calc")
            tool = engine.tools.get("python")
            assert isinstance(tool, Python)
            return [tool_text(m) for m in engine.session.messages()[2::2]]
        finally:
            await engine.aclose()

    first, second, third, fourth, *_ = asyncio.run(go())
    assert first == "[no output]"
    assert "hi" in second and "from-child" in second and "Out: 42" in second
    assert "ZeroDivisionError" in third and "<cell 3>" in third
    assert "fresh interpreter" in fourth and "NameError" in fourth


def test_rewind_combines_python_cells_into_one_call(tmp_path: Path) -> None:
    import json

    from rewind.messages import AssistantMessage

    py = sys.executable
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("python", code="a = 1", interpreter=py)),
            says(call("python", code="b = a +")),  # syntax error: left out
            says(call("python", code="b = a + 1")),
            says(call("rewind", to="drop_work", summary="set a and b")),
            says(call("python", code="b")),
            says(text="ok"),
        ],
        tools=("python", "rewind"),
    )

    async def go() -> None:
        try:
            await engine.run("calc")
        finally:
            await engine.aclose()

    asyncio.run(go())
    messages = engine.session.messages()
    combined = messages[1]
    assert isinstance(combined, AssistantMessage)
    args = json.loads(combined.tool_calls[0].arguments)
    assert args == {"code": "a = 1\n\nb = a + 1", "interpreter": py}
    assert "2 cells combined" in tool_text(messages[2])
    assert [m.role for m in messages[3:5]] == ["assistant", "tool"]  # the rewind call + note
    assert "Out: 2" in tool_text(messages[6])  # interpreter state survived the rewind
