from typing import Optional


class Foo:
    def __init__(self) -> None:
        self.v = 1

    def get(self) -> int:
        return self.v


def find(k: int) -> Optional[Foo]:
    if k > 0:
        return Foo()
    return None


def call(k: int) -> int:
    x: Optional[Foo] = find(k)
    return x.get()


assert call(1) == 1
