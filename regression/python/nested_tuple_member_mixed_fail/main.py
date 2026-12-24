# (1, 1) == (1.0, 1), so the pair is a member.
def check(one: int) -> None:
    assert (one, 1) not in ((1.0, 1), 2)


check(1)
