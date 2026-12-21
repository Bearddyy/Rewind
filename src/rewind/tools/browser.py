"""Web browsing through the persistent browser belonging to the root chat."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from rewind.browser import BrowserError, BrowserPage, SearchPage
from rewind.output import clip_output
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult


class BrowserParams(ToolParams):
    action: Literal[
        "open",
        "fetch",
        "search",
        "pause",
        "resume",
        "status",
        "close",
        "enable",
        "disable",
        "configure",
    ] = Field(description="open/fetch a URL, search the web, or control the browser session.")
    url: str | None = Field(
        default=None,
        description="HTTP(S) URL for open/fetch. fetch uses HTTP first, then Chromium.",
    )
    query: str | None = Field(default=None, description="Search query; required for action=search.")
    proxy: str | None = Field(
        default=None,
        description="Proxy URL for action=configure; an empty string uses direct/VPN routing.",
    )
    max_results: int = Field(default=5, ge=1, le=10, description="Maximum search results.")


class Browser(Tool[BrowserParams]):
    name = "browser"
    description = (
        "Browse the web with a persistent Chromium profile shared by this chat. Actions: "
        "open (always run JavaScript in Chromium), fetch (HTTP first, Chromium fallback), "
        "search (DuckDuckGo), pause (end the turn and leave a CAPTCHA page open), resume "
        "(reload the paused page after solving it), enable, disable, configure (set proxy; "
        "empty string for direct/VPN routing), status, close. Cookies, login state and "
        "proxy settings persist between calls and Rewind restarts. The initial routing can "
        "also be set with REWIND_BROWSER_PROXY."
    )

    async def run(self, args: BrowserParams, ctx: ToolContext) -> ToolResult:
        browser = ctx.browser
        try:
            if args.action in {"open", "fetch"}:
                if not args.url:
                    return ToolResult.error(f"browser {args.action} requires url")
                page = await (
                    browser.open(args.url) if args.action == "open" else browser.fetch(args.url)
                )
                return ToolResult.text(self._page_text(page, ctx))
            if args.action == "search":
                if not args.query:
                    return ToolResult.error("browser search requires query")
                return ToolResult.text(
                    self._search_text(await browser.search(args.query, args.max_results), ctx)
                )
            if args.action == "pause":
                await browser.pause()
                ctx.end_turn()
                return ToolResult.text(
                    "Browser paused. Solve the challenge in the visible browser window, then ask "
                    'me to continue; I can call browser(action="resume").'
                )
            if args.action == "resume":
                return ToolResult.text(self._page_text(await browser.resume(), ctx))
            if args.action == "enable":
                await browser.set_enabled(True)
                return ToolResult.text("Browser enabled.\n" + await browser.status())
            if args.action == "disable":
                await browser.set_enabled(False)
                return ToolResult.text("Browser disabled.\n" + await browser.status())
            if args.action == "configure":
                if args.proxy is None:
                    return ToolResult.error(
                        "browser configure requires proxy (use '' for direct/VPN)"
                    )
                await browser.configure(args.proxy)
                return ToolResult.text(
                    "Browser proxy updated; the next browsing call uses the new route.\n"
                    + await browser.status()
                )
            if args.action == "status":
                return ToolResult.text(await browser.status())
            await browser.close()
            return ToolResult.text("Browser closed. Its persistent profile and cookies were kept.")
        except BrowserError as exc:
            return ToolResult.error(str(exc))

    @staticmethod
    def _page_text(page: BrowserPage, ctx: ToolContext) -> str:
        heading = [
            f"URL: {page.url}",
            f"Title: {page.title or '[none]'}",
            f"Engine: {page.engine}" + (f"; HTTP {page.status}" if page.status is not None else ""),
        ]
        if page.notice:
            heading.append(page.notice)
        body = clip_output(
            "\n".join([*heading, "", page.text]),
            save_to=ctx.data_dir / "outputs" / f"{ctx.call.id}.log",
            max_chars=24_000,
        )
        return body

    @staticmethod
    def _search_text(page: SearchPage, ctx: ToolContext) -> str:
        lines = [f"Search: {page.query}", f"Engine: {page.engine}"]
        for number, result in enumerate(page.results, 1):
            lines.extend([f"\n{number}. {result.title}", result.url])
            if result.snippet:
                lines.append(result.snippet)
        if not page.results:
            lines.extend(["", "No results found.", page.text])
        elif page.notice:
            lines.extend(["", page.notice])
        return clip_output(
            "\n".join(lines),
            save_to=ctx.data_dir / "outputs" / f"{ctx.call.id}.log",
            max_chars=24_000,
        )
