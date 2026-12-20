import pytest
from pydantic import Field

from rewind.tools import (
    Tool,
    ToolContext,
    ToolParams,
    ToolRegistry,
    ToolResult,
    registry,
)
from rewind.tools.base import ToolArgumentError


class EchoParams(ToolParams):
    text: str = Field(description="What to echo.")
    times: int = 1


class Echo(Tool[EchoParams], register=False):
    name = "echo"
    description = "Echo text."

    async def run(self, args: EchoParams, ctx: ToolContext) -> ToolResult:
        return ToolResult.text(args.text * args.times)


def test_builtins_registered() -> None:
    for name in ("bash", "read", "edit", "write", "python", "agent", "rewind"):
        assert registry.get(name) is not None


def test_params_model_comes_from_generic_argument() -> None:
    assert Echo.params_model is EchoParams
    assert registry.get("echo") is None  # register=False


def test_schema_drops_titles_but_keeps_descriptions() -> None:
    schema = Echo.schema().parameters
    assert "title" not in schema
    assert "title" not in schema["properties"]["text"]
    assert schema["properties"]["text"]["description"] == "What to echo."
    assert schema["required"] == ["text"]


def test_parse_errors_include_schema() -> None:
    with pytest.raises(ToolArgumentError, match="Expected parameters"):
        Echo().parse('{"txt": "x"}')
    assert Echo().parse('{"text": "x"}').text == "x"


def test_registry_rejects_name_clash() -> None:
    local = ToolRegistry()
    local.add(Echo)

    class Other(Tool[EchoParams], register=False):
        name = "echo"
        description = "Another."

        async def run(self, args: EchoParams, ctx: ToolContext) -> ToolResult:
            return ToolResult.text("")

    with pytest.raises(ValueError, match="already registered"):
        local.add(Other)
