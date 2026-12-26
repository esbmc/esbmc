# #13412: a set returned by a function compares by its elements.
def mk() -> set[int]:
    return {1, 2}


def fz() -> frozenset[int]:
    return frozenset({3})


assert mk() == {1, 2}
assert {2, 1} == mk()
assert mk() != {1, 3}
assert fz() == frozenset({3})
