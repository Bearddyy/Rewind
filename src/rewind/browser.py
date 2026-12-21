"""Persistent, proxy-aware web browsing for one Rewind chat.

The service owns a Playwright browser and its profile.  Engines in a chat share
one instance; the root engine closes it when the chat closes.  HTTP is used for
ordinary fetches, while ``open`` and challenged pages use the real browser.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast
from urllib.parse import parse_qs, unquote, urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup
from playwright._impl._api_structures import SetCookieParam
from playwright.async_api import ProxySettings

if TYPE_CHECKING:
    from playwright.async_api import BrowserContext, Page, Playwright

MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 5
DEFAULT_TIMEOUT = 30.0
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
CHALLENGE_MARKERS = (
    "cf-chl",
    "checking your browser",
    "verify you are human",
    "are you a robot?",
    "just a moment...",
    "attention required! | cloudflare",
    "recaptcha",
    "captcha",
)


class BrowserError(RuntimeError):
    """A browsing operation could not be completed."""


@dataclass(frozen=True)
class ProxyConfig:
    server: str
    username: str | None = None
    password: str | None = None

    @property
    def socks(self) -> bool:
        return self.server.startswith(("socks4://", "socks5://", "socks5h://"))


@dataclass(frozen=True)
class BrowserConfig:
    proxy: ProxyConfig | None = None
    headless: bool | None = None
    timeout: float = DEFAULT_TIMEOUT
    allow_private: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> BrowserConfig:
        env = os.environ if env is None else env
        proxy = None
        raw_proxy = env.get("REWIND_BROWSER_PROXY", "").strip()
        if raw_proxy:
            proxy = parse_proxy(raw_proxy)
        raw_headless = env.get("REWIND_BROWSER_HEADLESS")
        headless = None
        if raw_headless is not None:
            headless = raw_headless.strip().lower() not in {"0", "false", "no", "off"}
        try:
            timeout = float(env.get("REWIND_BROWSER_TIMEOUT", DEFAULT_TIMEOUT))
        except ValueError as exc:
            raise BrowserError("REWIND_BROWSER_TIMEOUT must be a number") from exc
        if not 1 <= timeout <= 300:
            raise BrowserError("REWIND_BROWSER_TIMEOUT must be between 1 and 300 seconds")
        return cls(
            proxy=proxy,
            headless=headless,
            timeout=timeout,
            allow_private=env.get("REWIND_BROWSER_ALLOW_PRIVATE", "0").lower()
            in {"1", "true", "yes", "on"},
        )

    @property
    def use_headless(self) -> bool:
        if self.headless is not None:
            return self.headless
        # A visible window is useful for CAPTCHAs when a desktop is available;
        # servers and CI default to headless operation.
        return not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True)
class BrowserPage:
    url: str
    title: str
    text: str
    status: int | None
    engine: Literal["http", "browser"]
    challenge: bool = False
    notice: str = ""
    html: str = ""


@dataclass(frozen=True)
class SearchPage:
    query: str
    results: tuple[SearchResult, ...]
    engine: Literal["http", "browser"]
    text: str
    notice: str = ""


def parse_proxy(raw: str) -> ProxyConfig:
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https", "socks4", "socks5", "socks5h"}:
        raise BrowserError("proxy must use http, https, socks4, or socks5 URL")
    try:
        port = parsed.port
    except ValueError as exc:
        raise BrowserError("proxy URL has an invalid port") from exc
    if not parsed.hostname or port is None:
        raise BrowserError("proxy URL must include a host and port")
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    server = urlunsplit((parsed.scheme, f"{host}:{port}", "", "", ""))
    return ProxyConfig(
        server=server,
        username=unquote(parsed.username) if parsed.username else None,
        password=unquote(parsed.password) if parsed.password else None,
    )


def validate_url(raw: str, *, allow_private: bool = False) -> str:
    """Allow HTTP(S) URLs and reject non-public addresses unless explicitly enabled."""
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise BrowserError("only absolute http:// and https:// URLs are supported")
    try:
        port = parsed.port
    except ValueError as exc:
        raise BrowserError("URL has an invalid port") from exc
    if parsed.username or parsed.password:
        raise BrowserError("URLs containing user information are not supported")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise BrowserError(f"could not resolve {parsed.hostname}: {exc}") from exc
    if not addresses:
        raise BrowserError(f"could not resolve {parsed.hostname}")
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if allow_private:
            continue
        if not ip.is_global or ip.is_loopback or ip.is_link_local or ip.is_private:
            raise BrowserError(
                f"refusing non-public address {ip} for {parsed.hostname}; "
                "set REWIND_BROWSER_ALLOW_PRIVATE=1 for local browsing"
            )
    return raw


def page_text(html: str) -> tuple[str, str]:
    """Extract a useful title and readable text without scripts and navigation chrome."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for element in soup(["script", "style", "noscript", "svg"]):
        element.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    for element in root.find_all(["nav", "footer"]):
        element.decompose()
    text = root.get_text("\n", strip=True)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return title, "\n".join(line for line in lines if line)


def is_challenge(title: str, text: str) -> bool:
    lowered = f"{title}\n{text}".lower()
    if not any(marker in lowered for marker in CHALLENGE_MARKERS):
        return False
    # A normal article can mention CAPTCHA without being a challenge page.
    return len(text) < 1200 or "just a moment" in lowered or "cf-chl" in lowered


class BrowserService:
    """One serialized browser session and profile for a root chat."""

    def __init__(self, profile_dir: Path, config: BrowserConfig | None = None) -> None:
        self.profile_dir = profile_dir
        self.config = config or BrowserConfig.from_env()
        self.settings_path = profile_dir / "rewind-browser.json"
        self._enabled = True
        self._lock = asyncio.Lock()
        self._playwright: Playwright | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._current_url: str | None = None
        self._paused = False
        self._load_settings()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def current_url(self) -> str | None:
        return self._current_url

    @property
    def paused(self) -> bool:
        return self._paused

    async def configure(self, proxy: str) -> None:
        """Change routing and restart the browser, retaining its on-disk profile."""
        parsed = parse_proxy(proxy) if proxy.strip() else None
        async with self._lock:
            self.config = replace(self.config, proxy=parsed)
            self._save_settings()
            await self._restart_browser_locked()

    async def set_enabled(self, enabled: bool) -> None:
        async with self._lock:
            if self._enabled == enabled:
                return
            self._enabled = enabled
            self._save_settings()
            await self._restart_browser_locked()

    def _load_settings(self) -> None:
        if not self.settings_path.exists():
            return
        try:
            loaded: object = json.loads(self.settings_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                return
            data = cast(dict[str, object], loaded)
            raw_proxy = data.get("proxy")
            proxy = None
            if isinstance(raw_proxy, dict):
                saved_proxy = cast(dict[str, object], raw_proxy)
                username = saved_proxy.get("username")
                password = saved_proxy.get("password")
                proxy = ProxyConfig(
                    server=str(saved_proxy["server"]),
                    username=username if isinstance(username, str) else None,
                    password=password if isinstance(password, str) else None,
                )
            self._enabled = bool(data.get("enabled", True))
            self.config = replace(self.config, proxy=proxy)
        except (OSError, ValueError, TypeError, KeyError, BrowserError):
            # A damaged settings file should not make the chat impossible to open.
            return

    def _save_settings(self) -> None:
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        proxy = self.config.proxy
        data = {
            "enabled": self._enabled,
            "proxy": {
                "server": proxy.server,
                "username": proxy.username,
                "password": proxy.password,
            }
            if proxy
            else None,
        }
        temporary = self.settings_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
        temporary.replace(self.settings_path)

    def _require_enabled_locked(self) -> None:
        if not self._enabled:
            raise BrowserError("browser is disabled; use browser(action='enable') first")

    async def open(self, url: str) -> BrowserPage:
        async with self._lock:
            return await self._open_locked(url)

    async def fetch(self, url: str) -> BrowserPage:
        async with self._lock:
            self._require_enabled_locked()
            await self._ensure_context_locked()
            if self.config.proxy is None or not self.config.proxy.socks:
                try:
                    return await self._http_get_locked(url)
                except BrowserError:
                    # A challenge or an HTTP/anti-bot response is retried by the
                    # real browser, which shares cookies and the persistent profile.
                    pass
            return await self._open_locked(url)

    async def search(self, query: str, max_results: int = 5) -> SearchPage:
        async with self._lock:
            self._require_enabled_locked()
            await self._ensure_context_locked()
            search_url = (
                "https://html.duckduckgo.com/html/?" + httpx.QueryParams({"q": query}).__str__()
            )
            if self.config.proxy is None or not self.config.proxy.socks:
                try:
                    page = await self._http_get_locked(search_url)
                    results = parse_search_results(page.html)
                    if results or page.challenge:
                        return SearchPage(
                            query,
                            tuple(results[:max_results]),
                            page.engine,
                            page.text,
                            page.notice,
                        )
                except BrowserError:
                    pass
            page = await self._open_locked(search_url)
            return SearchPage(
                query,
                tuple(parse_search_results(page.html)[:max_results]),
                "browser",
                page.text,
                page.notice,
            )

    async def pause(self) -> None:
        async with self._lock:
            if self._page is None or self._current_url is None:
                raise BrowserError("open a page before pausing the browser")
            self._paused = True
            with contextlib.suppress(Exception):
                await self._page.bring_to_front()  # type: ignore[attr-defined]

    async def resume(self) -> BrowserPage:
        async with self._lock:
            self._require_enabled_locked()
            if self._current_url is None:
                raise BrowserError("there is no paused page to resume")
            self._paused = False
            return await self._open_locked(self._current_url)

    async def status(self) -> str:
        async with self._lock:
            title = ""
            if self._page is not None:
                with contextlib.suppress(Exception):
                    title = await self._page.title()
            proxy = self.config.proxy.server if self.config.proxy else "direct (VPN/system route)"
            state = (
                "paused"
                if self._paused
                else "ready"
                if self._context is not None
                else "not started"
            )
            return "\n".join(
                [
                    f"Profile: {self.profile_dir}",
                    f"Enabled: {'yes' if self._enabled else 'no'}",
                    f"Proxy: {proxy}",
                    f"State: {state}",
                    f"Current URL: {self._current_url or '[none]'}",
                    f"Title: {title or '[none]'}",
                ]
            )

    async def close(self) -> None:
        async with self._lock:
            await self._close_locked()

    async def _restart_browser_locked(self) -> None:
        current_url, paused = self._current_url, self._paused
        await self._close_locked()
        self._current_url, self._paused = current_url, paused

    async def _close_locked(self) -> None:
        context, self._context = self._context, None
        _page, self._page = self._page, None
        playwright, self._playwright = self._playwright, None
        self._current_url = None
        self._paused = False
        if context is not None:
            with contextlib.suppress(Exception):
                await context.close()
        if playwright is not None:
            with contextlib.suppress(Exception):
                await playwright.stop()

    aclose = close

    async def _ensure_context_locked(self) -> None:
        if self._context is not None:
            return
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            from playwright.async_api import async_playwright

            playwright = await async_playwright().start()
            self._playwright = playwright
            proxy: ProxySettings | None = None
            if self.config.proxy is not None:
                proxy = ProxySettings(server=self.config.proxy.server)
                if self.config.proxy.username:
                    proxy["username"] = self.config.proxy.username
                if self.config.proxy.password:
                    proxy["password"] = self.config.proxy.password
            self._context = await playwright.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                headless=self.config.use_headless,
                proxy=proxy,
                locale="en-US",
                viewport={"width": 1440, "height": 900},
                user_agent=USER_AGENT,
                extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
                args=["--disable-blink-features=AutomationControlled"],
            )
            self._page = (
                self._context.pages[0] if self._context.pages else await self._context.new_page()
            )
        except Exception as exc:
            await self._close_locked()
            raise BrowserError(
                f"could not start Chromium (run 'playwright install chromium' if needed): {exc}"
            ) from exc

    async def _open_locked(self, raw_url: str) -> BrowserPage:
        self._require_enabled_locked()
        url = validate_url(raw_url, allow_private=self.config.allow_private)
        await self._ensure_context_locked()
        assert self._page is not None
        try:
            response = await self._page.goto(
                url, wait_until="domcontentloaded", timeout=self.config.timeout * 1000
            )
            with contextlib.suppress(Exception):
                await self._page.wait_for_load_state("networkidle", timeout=3000)
            final_url = self._page.url
            validate_url(final_url, allow_private=self.config.allow_private)
            title = await self._page.title()
            html = await self._page.content()
            parsed_title, text = page_text(html)
            title = title or parsed_title
            challenge = is_challenge(title, text)
            self._current_url = final_url
            self._paused = False
            return BrowserPage(
                final_url,
                title,
                text,
                response.status if response is not None else None,
                "browser",
                challenge,
                "CAPTCHA or human-verification challenge; use browser pause, solve it in the "
                "browser window, then browser resume."
                if challenge
                else "",
                html,
            )
        except Exception as exc:
            raise BrowserError(f"browser could not open {url}: {exc}") from exc

    async def _http_get_locked(self, raw_url: str) -> BrowserPage:
        assert self._context is not None
        url = validate_url(raw_url, allow_private=self.config.allow_private)
        proxy = None
        if self.config.proxy is not None:
            auth = None
            if self.config.proxy.username:
                auth = (self.config.proxy.username, self.config.proxy.password or "")
            proxy = httpx.Proxy(url=self.config.proxy.server, auth=auth)
        timeout = httpx.Timeout(self.config.timeout)
        async with httpx.AsyncClient(
            proxy=proxy, timeout=timeout, follow_redirects=False, trust_env=False
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                cookies = await self._context.cookies(url)
                headers = {
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.9",
                }
                if cookies:
                    headers["Cookie"] = "; ".join(
                        f"{cookie.get('name', '')}={cookie.get('value', '')}" for cookie in cookies
                    )
                request = client.build_request("GET", url, headers=headers)
                response = await client.send(request, stream=True)
                try:
                    if response.is_redirect and response.headers.get("location"):
                        next_url = validate_url(
                            str(response.url.join(response.headers["location"])),
                            allow_private=self.config.allow_private,
                        )
                        await self._save_http_cookies(response, url)
                        url = next_url
                        continue
                    body = await self._read_limited(response)
                    await self._save_http_cookies(response, url)
                    content_type = response.headers.get("content-type", "")
                    self._current_url = str(response.url)
                    if not content_type.startswith(("text/html", "application/xhtml")):
                        return BrowserPage(
                            str(response.url),
                            "",
                            f"[{content_type or 'binary content'}]",
                            response.status_code,
                            "http",
                        )
                    encoding = response.encoding or "utf-8"
                    html = body.decode(encoding, errors="replace")
                    title, text = page_text(html)
                    challenge = is_challenge(title, text)
                    if challenge or response.status_code in {403, 429, 503}:
                        return await self._open_locked(str(response.url))
                    self._paused = False
                    return BrowserPage(
                        str(response.url), title, text, response.status_code, "http", html=html
                    )
                finally:
                    await response.aclose()
        raise BrowserError(f"too many redirects while fetching {raw_url}")

    @staticmethod
    async def _read_limited(response: httpx.Response) -> bytes:
        chunks: list[bytes] = []
        size = 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                raise BrowserError(f"response exceeds {MAX_BODY_BYTES} bytes")
            chunks.append(chunk)
        return b"".join(chunks)

    async def _save_http_cookies(self, response: httpx.Response, url: str) -> None:
        assert self._context is not None
        host = urlsplit(url).hostname or ""
        cookies: list[SetCookieParam] = []
        for cookie in response.cookies.jar:
            cookies.append(
                SetCookieParam(
                    name=cookie.name,
                    value=cookie.value or "",
                    domain=cookie.domain or host,
                    path=cookie.path or "/",
                    secure=bool(cookie.secure),
                )
            )
        if cookies:
            await self._context.add_cookies(cookies)


def parse_search_results(html: str) -> list[SearchResult]:
    soup = BeautifulSoup(html, "html.parser")
    results: list[SearchResult] = []
    for result in soup.select(".result"):
        link = result.select_one(".result__a")
        if link is None:
            continue
        href = link.get("href", "")
        if isinstance(href, list):
            href = href[0] if href else ""
        href = str(href)
        if href.startswith(("//duckduckgo.com/l/", "/l/?")):
            absolute = urljoin("https://html.duckduckgo.com", href)
            href = parse_qs(urlsplit(absolute).query).get("uddg", [href])[0]
        title = link.get_text(" ", strip=True)
        snippet_node = result.select_one(".result__snippet")
        snippet = snippet_node.get_text(" ", strip=True) if snippet_node else ""
        if title and href:
            results.append(SearchResult(title, href, snippet))
    return results
