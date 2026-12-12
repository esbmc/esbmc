class C:

    def __init__(self, v: list[float]) -> None:
        self._v: list[float] = v

    def __getitem__(self, i: int) -> float:
        return self._v[i]


calls: list[int] = []


def g() -> C:
    calls.append(1)
    out: list[float] = [1.0, 2.0]
    return C(out)


assert g()[1] == 2.0
assert len(calls) == 1
