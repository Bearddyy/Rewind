import random

import pytest

from rewind.edits import EditError, Replacement, apply_edits, canonical_edits


def test_apply_edits_matches_against_original() -> None:
    text = "a\nb\nc\n"
    # The second edit's old text only exists in the original, not after the first edit.
    result = apply_edits(
        text, [Replacement(old="a\n", new="b\n"), Replacement(old="b\nc", new="X")]
    )
    assert result == "b\nX\n"


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ([Replacement(old="zzz", new="")], "not found"),
        ([Replacement(old="x", new="")], "appears 2 times"),
        ([Replacement(old="", new="y")], "empty"),
        ([Replacement(old="x\ny", new=""), Replacement(old="y", new="")], "overlap"),
    ],
)
def test_apply_edits_errors(edits: list[Replacement], message: str) -> None:
    with pytest.raises(EditError, match=message):
        apply_edits("x\ny\nx\n", edits)


def test_not_found_suggests_closest_line() -> None:
    with pytest.raises(EditError, match="Closest line"):
        apply_edits("def fetch(url):\n    pass\n", [Replacement(old="def fetch(uri):", new="")])


def test_canonical_edits_round_trip_random() -> None:
    rng = random.Random(1234)
    vocab = ["x = 1\n", "y = 2\n", "return x\n", "\n", "def f():\n", "    pass\n", "# note\n"]
    for _ in range(300):
        before_lines = [rng.choice(vocab) for _ in range(rng.randint(1, 30))]
        after_lines = list(before_lines)
        for _ in range(rng.randint(1, 4)):
            op = rng.choice(["insert", "delete", "replace"])
            position = rng.randrange(len(after_lines) + 1)
            if op == "insert":
                after_lines.insert(position, rng.choice(vocab) + "")
            elif after_lines and position < len(after_lines):
                if op == "delete":
                    del after_lines[position]
                else:
                    after_lines[position] = f"changed_{rng.randint(0, 9)}\n"
        before, after = "".join(before_lines), "".join(after_lines)
        if before == after:
            assert canonical_edits(before, after) == []
            continue
        edits = canonical_edits(before, after)
        assert apply_edits(before, edits) == after


def test_canonical_edits_are_small() -> None:
    before = "".join(f"line {i}\n" for i in range(100))
    after = before.replace("line 50\n", "line fifty\n")
    edits = canonical_edits(before, after)
    assert edits == [Replacement(old="line 50\n", new="line fifty\n")]
