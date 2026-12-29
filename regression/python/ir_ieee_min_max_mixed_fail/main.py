def largest(a: int, x: float) -> None:
    # max() returns the int, which no float equals.
    assert max(a, x) != 2**53 + 1


largest(2**53 + 1, 9007199254740992.0)
