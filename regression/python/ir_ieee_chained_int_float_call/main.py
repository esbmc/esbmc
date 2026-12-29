calls: int = 0


def limit(v: float) -> float:
    global calls
    calls = calls + 1
    return v


def f(k: int) -> None:
    # Each comparison of k with the call is by exact value: k is 2**53 + 1.
    assert not (1 < k <= limit(9007199254740992.0))
    assert not (k <= limit(9007199254740992.0) < 1e300)
    assert 1.0 < limit(9007199254740992.0) < k < 2**60
    assert calls == 3
    assert not (k < 5 < limit(9.0))
    assert calls == 3


f(2**53 + 1)
