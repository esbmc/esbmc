class C:

    def __init__(self) -> None:
        self._values: list[int] = [1]

    def _size(self) -> int:
        return len(self._values)


c = C()
assert len(c._values) == 1
assert c._size() == 2
