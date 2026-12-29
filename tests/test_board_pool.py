from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from board_helpers import HANG, RoleProvider, Script, board, finish
from starlette.testclient import TestClient
from test_board_models import RecordingScript, app_for

from rewind.board import pool
from rewind.board.models import Actor, BoardError
from rewind.config import ModelProfile
from rewind.provider import Provider

HUMAN = Actor(role="human")
MODELS = {
    "muse": {"base_url": "https://muse.example/v1", "model": "muse-large"},
    "fast": {"base_url": "https://fast.example/v1", "model": "fast-model"},
}


def test_parse_fills_ids_and_keeps_given_ones() -> None:
    entries = pool.parse(
        [{"model": "main:a", "seats": 2}, {"id": "m1", "model": "profile:muse", "seats": 4}, {}]
    )
    assert [(e.id, e.model, e.seats) for e in entries] == [
        ("m2", "main:a", 2),
        ("m1", "profile:muse", 4),
        ("m3", "", 1),
    ]
    assert pool.slots(entries)[:3] == [
        ("m2-1", "main:a"),
        ("m2-2", "main:a"),
        ("m1-1", "profile:muse"),
    ]
    assert pool.load(pool.dump(entries)) == entries


@pytest.mark.parametrize(
    "raw",
    [
        "nope",
        [1],
        [{"model": 3}],
        [{"seats": 0}],
        [{"seats": 99}],
        [{"seats": True}],
        [{"seats": "2"}],
        [{"id": "Bad Id"}],
        [{"id": "a"}, {"id": "a"}],
        [{"seats": 32}] * 3,
    ],
)
def test_parse_rejects_bad_pools(raw: object) -> None:
    with pytest.raises(BoardError):
        pool.parse(raw)


def test_a_damaged_stored_pool_means_no_pool() -> None:
    assert pool.load("{not json") == []
    assert pool.load('[{"seats": 0}]') == []
    assert pool.load("") == []


def test_http_pool_round_trip_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with TestClient(app_for(tmp_path, Script())) as client:
        assert client.get("/api/board").json()["worker_pool"] == []
        sent = [
            {"model": "main:main-default", "seats": 1},
            {"model": "profile:muse", "seats": 4},
        ]
        response = client.post("/api/board/worker-pool", json={"pool": sent})
        assert response.status_code == 200
        saved = response.json()["worker_pool"]
        assert [(e["model"], e["seats"]) for e in saved] == [
            ("main:main-default", 1),
            ("profile:muse", 4),
        ]
        assert len({e["id"] for e in saved}) == 2

        unknown = client.post("/api/board/worker-pool", json={"pool": [{"model": "profile:nope"}]})
        assert unknown.status_code == 400
        assert "unknown board model selector" in unknown.json()["error"]
        assert client.post("/api/board/worker-pool", json={"pool": "x"}).status_code == 400
        # a rejected save leaves the saved pool alone
        assert client.get("/api/board").json()["worker_pool"] == saved
        assert client.post("/api/board/worker-pool", json={"pool": []}).json()["worker_pool"] == []


class ByModel(RecordingScript):
    """Scripts keyed by the model a run was given, so concurrent seats don't share a queue."""

    def factory(self, profile: ModelProfile) -> Provider:
        self.profiles.append(profile)
        provider = RoleProvider(profile.model, self.by_role)
        self.providers.append(provider)
        return provider


def test_each_pool_seat_runs_its_own_model(tmp_path: Path) -> None:
    script = ByModel(**{"muse-large": finish("m"), "fast-model": finish("f")})
    scheduler, store = board(tmp_path, script, config={"models": MODELS}, seats=1)
    store.set_meta(
        pool.META_KEY,
        pool.dump(
            pool.parse(
                [
                    {"id": "a", "model": "profile:muse", "seats": 1},
                    {"id": "b", "model": "profile:fast", "seats": 1},
                ]
            )
        ),
    )
    first = store.create(HUMAN, title="one", role="worker", status="queued")
    second = store.create(HUMAN, title="two", role="worker", status="queued")

    result = asyncio.run(asyncio.wait_for(scheduler.run(), 20))

    assert result.counts == {"complete": 2}
    assert sorted(p.model for p in script.profiles) == ["fast-model", "muse-large"]
    claims = {
        store.get(t.id).summary: [e.detail for e in store.events(t.id) if "claimed by" in e.detail]
        for t in (first, second)
    }
    assert claims["m"] == ["claimed by a-1"]  # seat a runs muse
    assert claims["f"] == ["claimed by b-1"]  # seat b runs fast
    store.dispose()


def test_no_pool_keeps_generic_seats_and_role_models(tmp_path: Path) -> None:
    script = RecordingScript(worker=finish("a"))
    scheduler, store = board(tmp_path, script, config={"models": MODELS}, seats=2)
    assert [name for name, _ in scheduler._slots()] == ["seat-1", "seat-2"]  # pyright: ignore[reportPrivateUsage]
    store.create(HUMAN, title="x", role="worker", status="queued")
    assert asyncio.run(asyncio.wait_for(scheduler.run(), 20)).counts == {"complete": 1}
    store.dispose()


def test_selector_precedence(tmp_path: Path) -> None:
    scheduler, store = board(
        tmp_path,
        Script(),
        config={"models": MODELS, "roles": {"pinned": {"model": "fast"}}},
    )
    store.set_meta("orchestrator_model", "profile:fast")
    pick = scheduler._selector_for  # pyright: ignore[reportPrivateUsage]
    worker = store.create(HUMAN, title="w", role="worker", status="queued")
    own = store.create(HUMAN, title="o", role="worker", model="profile:fast", status="queued")
    pinned = store.create(HUMAN, title="p", role="pinned", status="queued")
    plan = store.create(HUMAN, title="plan", role="orchestrator", status="queued")
    assert pick(worker, "profile:muse") == "profile:muse"
    assert pick(own, "profile:muse") == "profile:fast"
    assert pick(pinned, "profile:muse") == "profile:muse"  # the pool decides, not the role
    assert pick(pinned, "") == ""  # no pool model: the role's own model applies
    assert pick(plan, "profile:muse") == "profile:fast"  # not a worker seat's model
    store.dispose()


def test_shrinking_the_pool_does_not_rename_seats(tmp_path: Path) -> None:
    scheduler, store = board(tmp_path, Script(), config={"models": MODELS})
    store.set_meta(
        pool.META_KEY, pool.dump(pool.parse([{"id": "a", "seats": 1}, {"id": "b", "seats": 2}]))
    )
    before = dict(scheduler._slots())  # pyright: ignore[reportPrivateUsage]
    store.set_meta(pool.META_KEY, pool.dump(pool.parse([{"id": "b", "seats": 2}])))
    after = dict(scheduler._slots())  # pyright: ignore[reportPrivateUsage]
    assert {"b-1", "b-2"} <= before.keys() and after.keys() == {"b-1", "b-2"}
    store.dispose()


def test_seat_cap_is_reported_and_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    app = app_for(tmp_path, Script())  # writes .rewind/board.toml; add the caps, then reload
    cfg = tmp_path / ".rewind" / "board.toml"
    text = cfg.read_text().replace('model = "muse-large"', 'model = "muse-large"\nmax_seats = 4', 1)
    text = text.replace("seats = 0", "seats = 0\nmain_max_seats = 2", 1)
    cfg.write_text(text + '\n[board.main_seat_caps]\n"main-default" = 3\n')
    with TestClient(app) as client:
        options = {m["id"]: m["max_seats"] for m in client.get("/api/board").json()["models"]}
        assert options == {"main:main-default": 3, "profile:muse": 4, "profile:fast": None}
        assert client.get("/api/board").json()["default_worker_cap"] == 3

        def save(model: str, seats: int) -> tuple[int, str]:
            body = {"pool": [{"model": model, "seats": seats}]}
            response = client.post("/api/board/worker-pool", json=body)
            return response.status_code, str(response.json().get("error", ""))

        assert save("profile:muse", 4)[0] == 200
        status, error = save("profile:muse", 5)
        assert status == 400 and "at most 4" in error
        assert save("main:main-default", 4)[0] == 400
        assert save("", 4)[0] == 400  # the role default is the main model: also capped
        assert save("main:main-default", 3)[0] == 200
        assert save("profile:fast", 16)[0] == 200  # no cap set: any number


def test_seat_cap_lookup(tmp_path: Path) -> None:
    scheduler, store = board(
        tmp_path,
        Script(),
        config={
            "models": {**MODELS, "muse": {**MODELS["muse"], "max_seats": 8}},
            "board": {"main_max_seats": 3, "main_seat_caps": {"special": 5}},
            "roles": {"worker": {"model": "muse"}, "thinker": {}},
        },
    )
    settings = scheduler.settings
    cap = scheduler.config.seat_cap
    assert cap("profile:muse", settings) == 8 and cap("profile:fast", settings) is None
    assert cap("main:x", settings) == 3 and cap("main:special", settings) == 5
    assert cap("", settings) == 8  # the worker role's own model
    assert cap("", settings, "thinker") == 3  # a role on the default (main) endpoint
    store.dispose()


def test_tasks_go_to_the_first_free_seat_whatever_their_role(tmp_path: Path) -> None:
    script = ByModel(**{"muse-large": finish("m"), "fast-model": finish("f")})
    scheduler, store = board(
        tmp_path,
        script,
        config={"models": MODELS, "roles": {"pinned": {"model": "fast"}}},
    )
    store.set_meta(
        pool.META_KEY, pool.dump(pool.parse([{"id": "a", "model": "profile:muse", "seats": 1}]))
    )
    # a role pinned to the "fast" model, but the only seat in the pool runs "muse"
    task = store.create(HUMAN, title="one", role="pinned", status="queued")

    result = asyncio.run(asyncio.wait_for(scheduler.run(), 20))

    assert result.counts == {"complete": 1}
    assert store.get(task.id).summary == "m"
    assert [p.model for p in script.profiles] == ["muse-large"]
    store.dispose()


def test_a_pool_of_eight_seats_runs_eight_tasks_at_once(tmp_path: Path) -> None:
    """Two endpoints, four seats each: eight ready tasks all start, on whichever seat was free,
    even when their role has a seat limit of its own."""
    hang = [HANG]
    script = ByModel(**{"muse-large": hang * 8, "fast-model": hang * 8})
    scheduler, store = board(
        tmp_path,
        script,
        config={"models": MODELS, "roles": {"limited": {"max_seats": 4}}},
    )
    store.set_meta(
        pool.META_KEY,
        pool.dump(
            pool.parse(
                [
                    {"id": "a", "model": "profile:fast", "seats": 4},
                    {"id": "b", "model": "profile:muse", "seats": 4},
                ]
            )
        ),
    )
    for n in range(8):
        store.create(HUMAN, title=f"t{n}", role="limited", status="queued")

    async def go() -> dict[str, int]:
        run = asyncio.create_task(scheduler.run(until_idle=False))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if len(scheduler.seats) == 8:
                break
        used: dict[str, int] = {}
        for seat in scheduler.seats.values():
            used[seat.selector] = used.get(seat.selector, 0) + 1
        scheduler.stop()
        await run
        return used

    assert asyncio.run(asyncio.wait_for(go(), 20)) == {"profile:fast": 4, "profile:muse": 4}
    store.dispose()


def test_dropdowns_offer_every_model_the_chat_can_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rewind.board import web
    from rewind.provider import ModelInfo

    async def listing(*_: object, **__: object) -> tuple[list[ModelInfo], list[str]]:
        return (
            [
                ModelInfo("main-default"),  # the default again: must not be listed twice
                ModelInfo("local-big"),
                ModelInfo("copilot/claude-x", "GitHub Copilot · Claude X", hosted=True),
            ],
            ["Copilot: slow today"],
        )

    monkeypatch.setattr(web, "list_models", listing)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with TestClient(app_for(tmp_path, Script())) as client:
        client.post("/api/board/models/refresh")
        state = client.get("/api/board").json()
        ids = [m["id"] for m in state["models"]]
        assert ids == [
            "main:main-default",
            "profile:muse",
            "profile:fast",
            "main:local-big",
            "main:copilot/claude-x",
        ]
        by_id = {m["id"]: m for m in state["models"]}
        assert by_id["main:copilot/claude-x"]["label"] == "copilot — Claude X"
        assert by_id["main:copilot/claude-x"]["group"] == "GitHub Copilot"
        assert by_id["main:local-big"]["group"] == "Main endpoint"
        assert state["models_error"] == "Copilot: slow today"

        # the listed models can be used by the orchestrator and as workers
        assert (
            client.post(
                "/api/board/orchestrator-model", json={"model": "main:local-big"}
            ).status_code
            == 200
        )
        pool_body = {"pool": [{"model": "main:local-big", "seats": 2}]}
        assert client.post("/api/board/worker-pool", json=pool_body).status_code == 200


def test_a_failing_listing_keeps_the_models_already_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rewind.board import web
    from rewind.provider import ModelInfo

    calls = {"n": 0}

    async def flaky(*_: object, **__: object) -> tuple[list[ModelInfo], list[str]]:
        calls["n"] += 1
        return ([ModelInfo("local-big")], []) if calls["n"] == 1 else ([], ["down"])

    monkeypatch.setattr(web, "list_models", flaky)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with TestClient(app_for(tmp_path, Script())) as client:
        client.post("/api/board/models/refresh")  # the open() call may or may not have run first
        client.post("/api/board/models/refresh")
        state = client.get("/api/board").json()
        assert "main:local-big" in [m["id"] for m in state["models"]]


def test_work_is_spread_over_the_endpoints_not_given_to_the_first_row(tmp_path: Path) -> None:
    """With fewer ready tasks than seats, the first pool row must not take them all."""
    script = ByModel(**{"muse-large": [HANG] * 8, "fast-model": [HANG] * 8})
    scheduler, store = board(tmp_path, script, config={"models": MODELS})
    store.set_meta(
        pool.META_KEY,
        pool.dump(
            pool.parse(
                [
                    {"id": "a", "model": "profile:fast", "seats": 4},
                    {"id": "b", "model": "profile:muse", "seats": 4},
                ]
            )
        ),
    )

    async def seats_after(tasks: int) -> dict[str, int]:
        for n in range(tasks):
            store.create(HUMAN, title=f"t{n}", role="worker", status="queued")
        run = asyncio.create_task(scheduler.run(until_idle=False))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if len(scheduler.seats) == tasks:
                break
        used: dict[str, int] = {}
        for seat in scheduler.seats.values():
            used[seat.selector] = used.get(seat.selector, 0) + 1
        scheduler.stop()
        await run
        return used

    assert asyncio.run(asyncio.wait_for(seats_after(2), 20)) == {
        "profile:fast": 1,
        "profile:muse": 1,
    }
    store.dispose()


def test_a_later_task_goes_to_the_endpoint_that_has_been_idle_longest(tmp_path: Path) -> None:
    scheduler, store = board(tmp_path, Script(), config={"models": MODELS})
    scheduler._last_used = {"a": 5, "b": 2}  # pyright: ignore[reportPrivateUsage]
    store.set_meta(
        pool.META_KEY,
        pool.dump(
            pool.parse(
                [
                    {"id": "a", "model": "profile:fast", "seats": 2},
                    {"id": "b", "model": "profile:muse", "seats": 2},
                ]
            )
        ),
    )
    store.create(HUMAN, title="one", role="worker", status="queued")

    async def one_pass() -> list[tuple[str, str]]:
        scheduler.tick()
        taken = [(s.name, s.selector) for s in scheduler.seats.values()]
        for seat in scheduler.seats.values():
            seat.runner.cancel()
        return taken

    assert asyncio.run(one_pass()) == [("b-1", "profile:muse")]
    store.dispose()
