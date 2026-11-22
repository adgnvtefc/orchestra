"""How amounts are written (interfaces/wording.py)."""

import pytest

from orchestra.interfaces import wording


@pytest.mark.parametrize("n, shown", [(1, "1 call"), (0, "0 calls"), (4163, "4,163 calls")])
def test_counts(n, shown):
    assert wording.count(n, "call") == shown


@pytest.mark.parametrize("seconds, shown", [(9.84, "9.8s"), (250, "4m 10s"), (41520, "11h 32m")])
def test_durations(seconds, shown):
    assert wording.duration(seconds) == shown


@pytest.mark.parametrize("n, shown", [(999, "999"), (9_999, "9,999"), (45_678, "46K"), (1_234_567, "1.2M")])
def test_token_counts(n, shown):
    assert wording.tokens(n) == shown
