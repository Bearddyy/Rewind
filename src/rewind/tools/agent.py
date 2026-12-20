"""Built-in agent tool: run a sub-agent and get its final answer."""

from __future__ import annotations

from pydantic import Field

from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult


class AgentParams(ToolParams):
    prompt: str = Field(description="Complete task for the sub-agent; it sees nothing else.")
    model: str | None = Field(
        default=None, description="Model profile name or model id. Defaults to the current model."
    )
    tools: list[str] | None = Field(
        default=None, description="Tool names the sub-agent may use. Defaults to all."
    )


class Agent(Tool[AgentParams]):
    name = "agent"
    description = (
        "Start a sub-agent with a fresh context to do a self-contained task and return its "
        "final answer. Use it for work whose details you do not need to keep."
    )

    async def run(self, args: AgentParams, ctx: ToolContext) -> ToolResult:
        answer = await ctx.spawn_agent(args.prompt, model=args.model, tools=args.tools)
        return ToolResult.text(answer or "[the sub-agent gave no answer]")
