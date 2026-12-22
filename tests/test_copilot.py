# Starlette's TestClient is untyped with the httpx backend.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
import asyncio
import stat
from pathlib import Path

import httpx
import pytest
from helpers import FakeProvider, call, make_engine, says
from starlette.testclient import TestClient
from test_web import config

from rewind import copilot
from rewind.config import ModelProfile, Settings
from rewind.messages import ImagePart, UserMessage
from rewind.provider import CompletionRequest, CopilotProvider
from rewind.web.server import create_app

MAIN = ModelProfile("main", "http://localhost:8080/v1", "local-model")


def test_token_is_private_and_resolves_copilot_ids(tmp_path: Path) -> None:
    with pytest.raises(copilot.CopilotError, match="rewind login copilot"):
        copilot.resolve(MAIN, tmp_path, "copilot/gpt-5-mini")
    path = copilot.save_token(tmp_path, "gho_secret", copilot.CLIENT_ID)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    profile = copilot.resolve(MAIN, tmp_path, "copilot/gpt-5-mini")
    assert (profile.kind, profile.model, profile.api_key) == ("copilot", "gpt-5-mini", "gho_secret")
    assert not profile.same_endpoint(MAIN)
    local = copilot.resolve(MAIN, tmp_path, "other-local")
    assert local.model == "other-local" and local.same_endpoint(MAIN)
    assert copilot.resolve(MAIN, tmp_path, None) is MAIN


def test_copilot_headers() -> None:
    async def go() -> None:
        provider = CopilotProvider("gho_x")
        assert provider._client.headers["X-GitHub-Api-Version"] == copilot.API_VERSION  # pyright: ignore[reportPrivateUsage]
        plain = CompletionRequest(model="m", messages=[UserMessage.of("hi")], initiator="agent")
        assert provider.request_headers(plain) == {"x-initiator": "agent"}
        image = ImagePart(media_type="image/png", data="AAAA")
        seen = CompletionRequest(model="m", messages=[UserMessage.of("look", [image])])
        assert provider.request_headers(seen) == {
            "x-initiator": "user",
            "Copilot-Vision-Request": "true",
        }
        await provider.aclose()

    asyncio.run(go())


def test_only_the_first_request_of_a_turn_is_the_users(tmp_path: Path) -> None:
    engine, provider = make_engine(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="done"),
            says(text="no"),  # the end-of-turn check
        ],
        reflect=True,
    )

    async def go() -> None:
        await engine.run("go")
        await engine.settle()

    asyncio.run(go())
    assert [r.initiator for r in provider.requests] == ["user", "agent", "agent"]


def test_switching_endpoint_switches_provider(tmp_path: Path) -> None:
    engine, provider = make_engine(tmp_path, [])
    other = FakeProvider([says(text="from copilot")])

    def factory(_: ModelProfile) -> FakeProvider:
        return other

    engine._provider_factory = factory  # pyright: ignore[reportPrivateUsage]
    copilot.save_token(tmp_path, "gho_x", copilot.CLIENT_ID)
    engine.set_model(profile=copilot.resolve(engine.config.model, tmp_path, "copilot/gpt-5-mini"))
    assert engine.provider is other
    reply = asyncio.run(engine.run("hi"))
    assert reply.content == "from copilot" and other.requests[0].model == "gpt-5-mini"
    assert provider.requests == []


def test_web_refuses_copilot_models_without_login(tmp_path: Path) -> None:
    app = create_app(config(tmp_path, FakeProvider([])))
    with TestClient(app) as client:
        chat = client.post("/api/sessions", json={}).json()
        bad = client.patch(f"/api/sessions/{chat['id']}", json={"model": "copilot/gpt-5-mini"})
        assert bad.status_code == 400 and "login" in bad.json()["error"]
        off = client.patch(f"/api/sessions/{chat['id']}", json={"check": False}).json()
        assert off["check"] is False


def test_the_chosen_app_is_remembered_and_its_logins_kept_apart(tmp_path: Path) -> None:
    assert copilot.client_id(tmp_path) == copilot.CLIENT_ID
    copilot.save_token(tmp_path, "gho_own", copilot.CLIENT_ID)
    copilot.choose_client_id(tmp_path, "Ov23other")
    assert copilot.client_id(tmp_path) == "Ov23other"
    assert copilot.load_token(tmp_path) is None  # Rewind.'s login isn't the other app's
    copilot.save_token(tmp_path, "gho_other", "Ov23other")
    assert copilot.load_token(tmp_path) == "gho_other"
    copilot.choose_client_id(tmp_path, None)
    assert copilot.client_id(tmp_path) == copilot.CLIENT_ID
    assert copilot.load_token(tmp_path) is None
    copilot.save_token(tmp_path, "pasted", None)  # a token given by hand works with either
    assert copilot.load_token(tmp_path) == "pasted"


def test_an_enterprise_github_is_remembered_and_its_api_used(tmp_path: Path) -> None:
    copilot.save_token(tmp_path, "gho_home", copilot.CLIENT_ID)
    copilot.choose_host(tmp_path, "https://Corp.ghe.com/")
    assert copilot.host(tmp_path) == "corp.ghe.com"
    assert copilot.load_token(tmp_path) is None  # a github.com login isn't corp's
    copilot.choose_client_id(tmp_path, "Ov23corp")  # both remembered, side by side
    assert (copilot.host(tmp_path), copilot.client_id(tmp_path)) == ("corp.ghe.com", "Ov23corp")
    api = "https://copilot-api.corp.ghe.com"
    copilot.save_token(tmp_path, "gho_corp", "Ov23corp", host="corp.ghe.com", api_url=api)
    profile = copilot.resolve(MAIN, tmp_path, "copilot/claude-x")
    assert (profile.base_url, profile.api_key) == (api, "gho_corp")
    copilot.choose_host(tmp_path, "github.com")
    assert copilot.host(tmp_path) == copilot.HOST and copilot.load_token(tmp_path) is None
    assert copilot.client_id(tmp_path) == "Ov23corp"  # going back leaves the app chosen


def test_where_each_github_keeps_its_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    assert copilot.rest_url("github.com") == "https://api.github.com"
    assert copilot.rest_url("corp.ghe.com") == "https://api.corp.ghe.com"
    assert copilot.rest_url("git.corp.example") == "https://git.corp.example/api/v3"
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        if "down" in str(request.url):
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"endpoints": {"api": "https://api.business.example/"}})

    real = httpx.AsyncClient

    def client(**kw: object) -> httpx.AsyncClient:
        return real(transport=httpx.MockTransport(answer), **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(copilot.httpx, "AsyncClient", client)

    def find(host: str) -> str:
        return asyncio.run(copilot.find_api_url("gho_x", host))

    assert find("corp.ghe.com") == "https://api.business.example"  # as Copilot says
    assert asked[-1] == "https://api.corp.ghe.com/copilot_internal/user"
    # when it won't say: the documented pattern on ghe.com, else github.com's
    assert find("down.ghe.com") == "https://copilot-api.down.ghe.com"
    assert find("git.down.example") == copilot.API_URL


def test_new_chats_default_to_the_first_model_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local: list[dict[str, object]] = [{"id": "zeta"}, {"id": "alpha"}]  # the endpoint's order
    hosted = [
        {"id": "embed", "model_picker_enabled": True, "supported_endpoints": ["/embeddings"]},
        {"id": "gpt-y", "model_picker_enabled": True, "supported_endpoints": ["/responses"]},
    ]

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host == "localhost":
            return httpx.Response(200, json={"data": local})
        return httpx.Response(200, json={"data": hosted})

    real = httpx.AsyncClient

    def client(**kw: object) -> httpx.AsyncClient:
        return real(transport=httpx.MockTransport(answer), **kw)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(httpx, "AsyncClient", client)
    unset = ModelProfile("main", "http://localhost:8080/v1", "")

    def default() -> str:
        return asyncio.run(copilot.default_model(unset, tmp_path))

    assert default() == "zeta"
    local.clear()  # nothing local: Copilot's first usable model, once logged in
    with pytest.raises(copilot.NoModel, match="rewind login copilot"):
        default()
    copilot.save_token(tmp_path, "gho_x", copilot.CLIENT_ID)
    assert default() == "copilot/gpt-y"
    # a Copilot default goes to Copilot, for the main chat and roles left unset
    settings = Settings(profiles={"main": unset, "editor": unset}, data_dir=tmp_path)
    settings, main = asyncio.run(copilot.with_default(settings, unset))
    assert main.model == "copilot/gpt-y" and main.kind == "openai"  # the endpoint's own
    assert copilot.resolve(main, tmp_path, None).kind == "copilot"
    editor = settings.profiles["editor"]
    assert (editor.kind, editor.model, editor.name) == ("copilot", "gpt-y", "editor")
