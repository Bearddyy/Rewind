"""Sub-agent tools: agent starts one, agents lists, waits for and controls them."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from rewind.agents import ENDED, AgentError, AgentPool, SubAgent
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult


class AgentParams(ToolParams):
    prompt: str = Field(
        description="The complete task. The sub-agent doesn't get your context or the "
        "conversation, only this: include the paths, findings so far and what to return."
    )
    wait: bool = Field(
        default=True,
        description="false: run in the background and carry on; its result comes to you "
        "when it ends.",
    )
    model: str | None = Field(
        default=None, description="Model profile name or model id. Defaults to the current model."
    )
    tools: list[str] | None = Field(
        default=None, description="Tool names the sub-agent may use. Defaults to all."
    )


class Agent(Tool[AgentParams]):
    name = "agent"
    description = (
        "Offload a self-contained task to a sub-agent. It starts with a fresh context and "
        "doesn't get yours, so the prompt must carry everything it needs. It returns only its "
        "final answer; its work stays out of your context. Several agent calls in one step "
        "run at once."
    )
    concurrent = True

    async def run(self, args: AgentParams, ctx: ToolContext) -> ToolResult:
        try:
            agent = ctx.start_agent(
                args.prompt, model=args.model, tools=args.tools, background=not args.wait
            )
        except Exception as exc:
            return ToolResult.error(f"could not start a sub-agent: {exc}")
        if not args.wait:
            return ToolResult.text(
                f"Started {agent.id} in the background. Its result comes to you when it "
                "ends; agents(...) checks on, waits for, messages or stops it."
            )
        return ToolResult.text(await ctx.wait_agent(agent))


class AgentsParams(ToolParams):
    action: Literal["list", "wait", "message", "interrupt", "pause", "resume", "kill"]
    id: str | None = Field(
        default=None,
        description='A sub-agent id. wait: also "any" or "all" (default all).',
    )
    message: str | None = Field(default=None, description="message: what to tell it.")
    timeout: float | None = Field(
        default=None, description="wait: give up after this many seconds."
    )


class Agents(Tool[AgentsParams]):
    name = "agents"
    description = (
        "Your sub-agents. list: their status. wait: until one (id), any or all end; returns "
        "results. message: tell one something (it reads it before its next step). "
        "interrupt: stop its current step, keep its context, wait for a message. "
        "pause / resume: hold it before its next request. kill: stop it for good."
    )

    async def run(self, args: AgentsParams, ctx: ToolContext) -> ToolResult:
        pool, me = ctx.agents, ctx.agent_id
        try:
            match args.action:
                case "list":
                    mine = pool.under(me)
                    if not mine:
                        return ToolResult.text("No sub-agents.")
                    return ToolResult.text(
                        "\n".join(
                            f"{a.id} [{a.status}{', result handed over' if a.ingested else ''}]"
                            f"{' under ' + a.parent if a.parent != me and a.parent else ''}: "
                            f"{' '.join(a.task.split())[:100]}"
                            for a in mine
                        )
                    )
                case "wait":
                    which = args.id or "all"
                    if which in ("any", "all"):
                        targets = [a for a in pool.children(me) if not a.ingested]
                        if not targets:
                            return ToolResult.text(
                                "Nothing to wait for: your sub-agents' results are already in "
                                "your context."
                                if pool.children(me)
                                else "No sub-agents."
                            )
                    else:
                        targets = [pool.get(which, under=me)]
                    ended = await pool.wait(targets, any_one=which == "any", timeout=args.timeout)
                    for agent in ended:
                        pool.ingest(agent)
                    still = [a.id for a in targets if a.status not in ENDED]
                    parts = [a.result for a in ended]
                    if still:
                        parts.append(f"Still running: {', '.join(still)}.")
                    return ToolResult.text("\n\n".join(parts))
                case "kill":
                    agent = await pool.stop(_pick(pool, args.id, me), by="agent")
                    pool.ingest(agent)
                    return ToolResult.text(agent.result)
                case "message":
                    if not args.message:
                        raise AgentError("message is required")
                    return ToolResult.text(pool.message(_pick(pool, args.id, me), args.message))
                case "interrupt":
                    return ToolResult.text(pool.interrupt(_pick(pool, args.id, me)))
                case "pause":
                    return ToolResult.text(pool.pause(_pick(pool, args.id, me)))
                case "resume":
                    return ToolResult.text(pool.resume(_pick(pool, args.id, me)))
        except AgentError as exc:
            return ToolResult.error(str(exc))


def _pick(pool: AgentPool, agent_id: str | None, me: str | None) -> SubAgent:
    if not agent_id:
        raise AgentError("id is required")
    return pool.get(agent_id, under=me)
