def scores() -> list[int]:
    return [2, 3, 2]


def digits() -> set[int]:
    return {1, 2}


assert len(set(scores())) == 2
assert digits() - set(scores()) == {1, 2}
