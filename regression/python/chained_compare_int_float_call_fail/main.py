def limit() -> float:
    return 9007199254740992.0


def f(k: int) -> None:
    # k is 2**53 + 1, which rounds to the limit but is above it.
    assert 1 < k <= limit()


f(2**53 + 1)
