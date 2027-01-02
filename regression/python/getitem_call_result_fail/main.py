class C:

    def __init__(self, v: list[float]) -> None:
        self._v: list[float] = v

    def __getitem__(self, i: int) -> float:
        return self._v[i]


def g() -> C:
    out: list[float] = [1.0, 2.0]
    return C(out)


assert g()[1] == 1.0
