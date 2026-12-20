"""Built-in bash tool."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import Field

from rewind.output import clip_output
from rewind.session import MessageEntry
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult


class BashParams(ToolParams):
    command: str = Field(description="Shell command, run with bash in the working directory.")
    timeout: float = Field(default=120, gt=0, le=3600, description="Seconds before it is killed.")


class Bash(Tool[BashParams]):
    name = "bash"
    description = (
        "Run a bash command. stdout and stderr are combined. Each call is a fresh shell in the "
        "working directory. Long output keeps its start, its end and error-looking lines."
    )

    async def run(self, args: BashParams, ctx: ToolContext) -> ToolResult:
        result = await ctx.sh(args.command, timeout=args.timeout)
        text = clip_output(result.output, save_to=ctx.data_dir / "outputs" / f"{ctx.call.id}.log")
        if result.timed_out:
            footer = f"[timed out after {args.timeout:g}s; process group killed]"
        elif result.exit_code:
            footer = f"[exit code {result.exit_code}]"
        else:
            footer = "" if text else "[no output]"
        body = "\n".join(part for part in (text, footer) if part)
        return ToolResult.text(body, is_error=result.timed_out or bool(result.exit_code))

    async def rewind_note(self, removed: Sequence[MessageEntry]) -> str | None:
        commands = [args.command for _, args in self.calls_in(removed)]
        if not commands:
            return None
        shown = "; ".join(c if len(c) <= 80 else c[:77] + "..." for c in commands[:5])
        more = f" (+{len(commands) - 5} more)" if len(commands) > 5 else ""
        return f"Bash commands run in the removed part (their effects remain): {shown}{more}"
