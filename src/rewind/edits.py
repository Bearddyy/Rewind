"""Exact-text edits: applying them, and deriving minimal ones from a before/after pair."""

from __future__ import annotations

import difflib
import itertools
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field


class Replacement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    old: str = Field(description="Exact text currently in the file. Must appear exactly once.")
    new: str = Field(description="Text to put in its place.")


class EditError(ValueError):
    pass


def occurrences(text: str, needle: str, limit: int = 1000) -> int:
    """Count matches of ``needle`` including overlapping ones (str.count skips those)."""
    count, start = 0, text.find(needle)
    while start >= 0 and count < limit:
        count += 1
        start = text.find(needle, start + 1)
    return count


def apply_edits(text: str, edits: Sequence[Replacement]) -> str:
    """Apply all edits against the *original* text at once.

    Every ``old`` must occur exactly once in ``text`` and the matches must not
    overlap. Matching against the original (not sequentially) means the order of
    edits never matters and one edit cannot create or destroy another's match.
    """
    if not edits:
        raise EditError("no edits given")
    spans: list[tuple[int, int, str]] = []
    for n, edit in enumerate(edits, 1):
        label = f"edit {n}" if len(edits) > 1 else "edit"
        if not edit.old:
            raise EditError(f"{label}: old text is empty; use write to create or replace a file")
        start = text.find(edit.old)
        if start < 0:
            raise EditError(
                f"{label}: old text not found in the file.{_closest_hint(text, edit.old)}"
            )
        count = occurrences(text, edit.old)
        if count > 1:
            raise EditError(
                f"{label}: old text appears {count} times; include more surrounding text "
                "so it matches exactly once"
            )
        spans.append((start, start + len(edit.old), edit.new))
    spans.sort()
    for (_, end, _), (start, _, _) in itertools.pairwise(spans):
        if start < end:
            raise EditError("edits overlap; merge them into one edit")
    out: list[str] = []
    position = 0
    for start, end, new in spans:
        out.append(text[position:start])
        out.append(new)
        position = end
    out.append(text[position:])
    return "".join(out)


def _closest_hint(text: str, old: str) -> str:
    first = next((line for line in old.splitlines() if line.strip()), "")
    if not first:
        return ""
    lines = text.splitlines()
    match = difflib.get_close_matches(first, lines, n=1, cutoff=0.6)
    if not match:
        stripped = {line.strip(): line for line in lines}
        match = difflib.get_close_matches(first.strip(), list(stripped), n=1, cutoff=0.6)
        match = [stripped[m] for m in match]
    return f" Closest line in the file: {match[0]!r}" if match else ""


def canonical_edits(before: str, after: str) -> list[Replacement]:
    """Smallest set of whole-line replacements that turns ``before`` into ``after``.

    Each change is widened with surrounding lines until its ``old`` text is unique
    in ``before``; changes whose widened ranges overlap are merged. The result
    satisfies :func:`apply_edits` exactly.
    """
    a = before.splitlines(keepends=True)
    b = after.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ops = [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal"]
    if not ops:
        return []

    def widen(i1: int, i2: int) -> tuple[int, int]:
        context = 0
        while True:
            lo, hi = max(0, i1 - context), min(len(a), i2 + context)
            chunk = "".join(a[lo:hi])
            if (chunk and occurrences(before, chunk, 2) == 1) or (lo == 0 and hi == len(a)):
                return lo, hi
            context += 1

    while True:
        ranges = [widen(i1, i2) for i1, i2, _, _ in ops]
        merged: list[tuple[int, int, int, int]] = []
        merged_ranges: list[tuple[int, int]] = []
        changed = False
        for op, rng in zip(ops, ranges, strict=True):
            if merged and rng[0] < merged_ranges[-1][1]:
                i1, _, j1, _ = merged[-1]
                merged[-1] = (i1, op[1], j1, op[3])
                merged_ranges[-1] = (merged_ranges[-1][0], max(rng[1], merged_ranges[-1][1]))
                changed = True
            else:
                merged.append(op)
                merged_ranges.append(rng)
        ops = merged
        if not changed:
            break

    edits: list[Replacement] = []
    for (i1, i2, j1, j2), (lo, hi) in zip(ops, ranges, strict=True):
        old = "".join(a[lo:hi])
        new = "".join(a[lo:i1]) + "".join(b[j1:j2]) + "".join(a[i2:hi])
        edits.append(Replacement(old=old, new=new))
    return edits
