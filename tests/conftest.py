import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from rewind.tools import rewind as rewind_tool


@pytest.fixture(autouse=True)
def any_rewind_is_worth_it() -> Iterator[None]:
    """Test contexts are tiny: make every rewind, unless a test sets MIN_SAVING itself."""
    saved = rewind_tool.MIN_SAVING
    rewind_tool.MIN_SAVING = -(10**9)
    yield
    rewind_tool.MIN_SAVING = saved


@pytest.fixture(autouse=True)
def no_model_listing_over_the_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """The board lists the endpoints' models when it opens; tests never go out for that."""
    from rewind.board import web

    async def none(*_: object, **__: object) -> tuple[list[object], list[str]]:
        return [], []

    monkeypatch.setattr(web, "list_models", none)
