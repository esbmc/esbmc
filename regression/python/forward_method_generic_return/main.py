from typing import Iterator


class C:
    def f(self) -> Iterator[int]:
        yield from self.g()

    def g(self) -> Iterator[int]:
        yield 1


c = C()
assert c is not None
