def scores() -> list[int]:
    return [2, 3, 2]


def digits() -> set[int]:
    return {1, 2}


assert set(scores()) == {2, 3}
assert len(frozenset(scores())) == 2
assert digits() | {5} == {1, 2, 5}
assert {5} | digits() == {1, 2, 5}
assert digits() & {2, 3} == {2}
assert digits() - {2} == {1}
assert digits() ^ set(scores()) == {1, 3}
