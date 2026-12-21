import asyncio
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from rewind.browser import (
    BrowserConfig,
    BrowserError,
    BrowserService,
    is_challenge,
    page_text,
    parse_proxy,
    parse_search_results,
    validate_url,
)


def serve(handler: type[BaseHTTPRequestHandler]) -> tuple[HTTPServer, threading.Thread]:
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_html_and_proxy_parsing() -> None:
    title, text = page_text(
        "<html><head><title>Example</title><script>hidden</script></head>"
        "<body><nav>menu</nav><main>Hello <b>world</b></main></body></html>"
    )
    assert title == "Example"
    assert text == "Hello\nworld"
    assert is_challenge("Just a moment...", "Checking your browser")
    assert not is_challenge("CAPTCHA guide", "A long article about CAPTCHAs" * 100)
    results = parse_search_results(
        '<div class="result"><a class="result__a" '
        'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa">Result</a>'
        '<a class="result__snippet">Snippet</a></div>'
    )
    assert len(results) == 1
    assert results[0].url == "https://example.com/a"
    proxy = parse_proxy("http://user:pass@[::1]:8080")
    assert proxy.server == "http://[::1]:8080"
    assert proxy.username == "user" and proxy.password == "pass"
    with pytest.raises(BrowserError):
        parse_proxy("http://localhost")
    with pytest.raises(BrowserError):
        validate_url("file:///tmp/example")


def test_fetch_cookies_javascript_and_pause(tmp_path: Path) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/set":
                body = b"<main>set</main>"
                self.send_response(200)
                self.send_header("Set-Cookie", "session=abc123; Path=/")
            elif self.path == "/cookie":
                body = f"<main>{self.headers.get('Cookie', '')}</main>".encode()
                self.send_response(200)
            elif self.path == "/js":
                body = (
                    b"<body><script>document.body.innerHTML='<main>rendered</main>'</script></body>"
                )
                self.send_response(200)
            else:
                body = b"<main>ok</main>"
                self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server, _ = serve(Handler)

    async def run() -> None:
        service = BrowserService(
            tmp_path / "profile", BrowserConfig(headless=True, allow_private=True, timeout=10)
        )
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            await service.fetch(base + "/set")
            cookie_page = await service.fetch(base + "/cookie")
            assert "session=abc123" in cookie_page.text
            assert cookie_page.engine == "http"
            page = await service.open(base + "/js")
            assert page.engine == "browser"
            assert "rendered" in page.text
            await service.pause()
            assert service.paused
            await service.resume()
            assert not service.paused
            assert service.current_url == base + "/js"
        finally:
            await service.close()

    try:
        asyncio.run(run())
    finally:
        server.shutdown()


def test_live_settings_survive_service_recreation(tmp_path: Path) -> None:
    async def run() -> None:
        profile = tmp_path / "profile"
        service = BrowserService(profile, BrowserConfig(headless=True))
        await service.configure("http://user:pass@127.0.0.1:8080")
        await service.set_enabled(False)
        with pytest.raises(BrowserError, match="disabled"):
            await service.fetch("http://example.com")
        await service.close()

        reopened = BrowserService(profile, BrowserConfig(headless=True))
        assert not reopened.enabled
        assert reopened.config.proxy is not None
        assert reopened.config.proxy.server == "http://127.0.0.1:8080"
        assert reopened.config.proxy.username == "user"
        await reopened.set_enabled(True)
        await reopened.configure("")
        assert reopened.enabled
        assert reopened.config.proxy is None
        await reopened.close()

    asyncio.run(run())


def test_browser_and_http_use_the_same_proxy(tmp_path: Path) -> None:
    class ProxyHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = (
                b"<html><head><title>Proxied</title></head>"
                b"<body><main>through proxy</main></body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server, _ = serve(ProxyHandler)
    real_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        if host == "example.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
        return real_getaddrinfo(host, port, *args, **kwargs)  # type: ignore[arg-type,return-value]

    async def run() -> None:
        service = BrowserService(
            tmp_path / "profile",
            BrowserConfig(
                proxy=parse_proxy(f"http://127.0.0.1:{server.server_port}"),
                headless=True,
                allow_private=True,
                timeout=10,
            ),
        )
        try:
            with patch("rewind.browser.socket.getaddrinfo", fake_getaddrinfo):
                page = await service.open("http://example.test/")
                assert page.title == "Proxied"
                assert page.engine == "browser"
                fetched = await service.fetch("http://example.test/")
                assert fetched.title == "Proxied"
                assert fetched.engine == "http"
        finally:
            await service.close()

    try:
        asyncio.run(run())
    finally:
        server.shutdown()
