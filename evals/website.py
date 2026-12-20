"""Edit tasks on the user's website repo (Flask app, CSS, Jinja templates).

Checks are mechanical: they compile single functions out of website.py (so
Flask is not needed) or compare exact file text.
"""

from __future__ import annotations

import ast
import re

from evals.core import Check, Task, Workspace, function_from

PATHS = ("website.py", "static/styles", "templates")
PY = "website.py"
CSS = "static/styles/main.css"
NAV = "templates/_nav.html"


def _parses(ws: Workspace) -> Check | None:
    try:
        ast.parse(ws.read(PY))
    except SyntaxError as exc:
        return Check(False, f"website.py no longer parses: {exc}")
    return None


def _behaves(ws: Workspace, name: str, cases: list[tuple[tuple[object, ...], object]]) -> Check:
    broken = _parses(ws)
    if broken:
        return broken
    try:
        fn = function_from(ws.read(PY), name, "import os, re, math")
    except Exception as exc:
        return Check(False, f"could not load {name}: {exc}")
    for args, want in cases:
        try:
            got = fn(*args)
        except Exception as exc:
            return Check(False, f"{name}{args!r} raised {type(exc).__name__}: {exc}")
        if got != want:
            return Check(False, f"{name}{args!r} = {got!r}, want {want!r}")
    return Check(True)


def _only_changed(ws: Workspace, rel: str, old: str, new: str) -> Check:
    want = ws.originals[rel].replace(old, new, 1)
    got = ws.read(rel)
    if got == want:
        return Check(True)
    if new not in got:
        return Check(False, f"{new!r} not found in {rel}")
    return Check(False, f"{rel} has other changes too")


def check_slugify(ws: Workspace) -> Check:
    return _behaves(
        ws,
        "slugify",
        [
            (("a" * 100 + ".jpg",), "a" * 60),
            (("My Holiday Photo.JPG",), "my-holiday-photo"),
            (("!!!.png",), "photo"),
            ((("x" * 59) + "-yz.jpg",), "x" * 59),
        ],
    )


def check_seen_watermark(ws: Workspace) -> Check:
    return _behaves(
        ws, "seen_watermark", [(("-5",), 0), (("7",), 7), ((None,), 0), (("x",), 0), (("0",), 0)]
    )


def check_parse_float(ws: Workspace) -> Check:
    return _behaves(
        ws,
        "parse_float",
        [(("1.5",), 1.5), (("nan",), None), (("inf",), None), (("-inf",), None), (("x",), None)],
    )


def check_photo_seq(ws: Workspace) -> Check:
    result = _behaves(ws, "photo_seq", [(("abc",), -1), (("000012-x",), 12), (("x-1",), -1)])
    if not result.ok:
        return result
    if "# --- notes added by a colleague" not in ws.read(PY):
        return Check(False, "the colleague's inserted block was lost (file overwritten?)")
    return result


def check_css_version(ws: Workspace) -> Check:
    return _only_changed(ws, PY, 'CSS_VERSION = "12"', 'CSS_VERSION = "13"')


def check_accent(ws: Workspace) -> Check:
    return _only_changed(ws, CSS, "  --accent: #ff5555;", "  --accent: #ff55ff;")


def check_rename_constant(ws: Workspace) -> Check:
    broken = _parses(ws)
    if broken:
        return broken
    source = ws.read(PY)
    if "TRACK_FRACTION" in source:
        return Check(False, "TRACK_FRACTION still present")
    want = ws.originals[PY].replace("TRACK_FRACTION", "TRACK_HEADROOM")
    return Check(source == want, "" if source == want else "other changes besides the rename")


def check_nav(ws: Workspace) -> Check:
    lines = ws.read(NAV).splitlines()
    about = next((i for i, line in enumerate(lines) if "/about" in line), None)
    if about is None:
        return Check(False, "ABOUT entry missing")
    nxt = lines[about + 1] if about + 1 < len(lines) else ""
    pattern = (
        r'^\s*<p><a href="/ascention">\{% if request.path == "/ascention" %\}##'
        r"\{% else %\}//\{% endif %\} ASCENTION</a></p>\s*$"
    )
    if not re.match(pattern, nxt):
        return Check(False, f"line after ABOUT is {nxt.strip()!r}")
    original = ws.originals[NAV].splitlines()
    rest = lines[: about + 1] + lines[about + 2 :]
    return Check(rest == original, "" if rest == original else "other nav lines changed")


def insert_colleague_block(ws: Workspace) -> None:
    """Shift photo_seq down and add a decoy, so remembered text is stale."""
    path = ws.root / PY
    source = path.read_text(encoding="utf-8")
    block = "# --- notes added by a colleague ---\n" + "".join(
        f"# photo pipeline note {i}: ids are NNNNNN-slug\n" for i in range(25)
    )
    decoy = (
        "\n\ndef legacy_photo_seq(photo_id: str) -> int:\n"
        '    """Old version kept for the migration script."""\n'
        "    try:\n"
        '        return int(photo_id.split("-", 1)[0])\n'
        "    except ValueError:\n"
        "        return 0\n\n\n"
    )
    anchor = "def photo_seq("
    path.write_text(source.replace(anchor, block + decoy + anchor, 1), encoding="utf-8")


TASKS = [
    Task(
        "css-version",
        ["Bump CSS_VERSION in website.py to 13."],
        check_css_version,
        [PY],
        2,
    ),
    Task(
        "slugify-60",
        ["In website.py, let slugify produce slugs up to 60 characters instead of 40."],
        check_slugify,
        [PY],
        2,
    ),
    Task(
        "seen-negative",
        ["In website.py, seen_watermark should also return 0 for negative numbers."],
        check_seen_watermark,
        [PY],
        4,
    ),
    Task(
        "parse-float-nan",
        ["website.py's parse_float should return None for nan and infinite values too."],
        check_parse_float,
        [PY],
        6,
    ),
    Task(
        "accent-colour",
        ["In static/styles/main.css change the --accent colour to #ff55ff. Change nothing else."],
        check_accent,
        [CSS],
        2,
    ),
    Task(
        "rename-constant",
        ["Rename the constant TRACK_FRACTION to TRACK_HEADROOM everywhere in website.py."],
        check_rename_constant,
        [PY],
        4,
    ),
    Task(
        "nav-entry",
        [
            "In templates/_nav.html add a nav entry for /ascention labelled ASCENTION, right "
            "after the ABOUT entry, following exactly the same pattern as the others."
        ],
        check_nav,
        [NAV],
        1,
    ),
    Task(
        "stale-photo-seq",
        [
            "Read photo_seq in website.py and tell me in one sentence what it does.",
            "Now make photo_seq return -1 instead of 0 when the id has no leading number. "
            "Someone else has been editing website.py since you looked, so be careful.",
        ],
        check_photo_seq,
        [PY],
        2 + 34,  # the colleague's block counts as changed lines too
        between_turns=[insert_colleague_block],
    ),
]
