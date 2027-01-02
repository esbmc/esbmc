# Base is never constructed: Child has its own __init__, so Base's never runs.
class Base(object):

    def __init__(self, **kwargs):
        self._configure(kwargs)

    def _configure(self, options) -> None:
        self.count = len(options)

    def half(self, n: int) -> int:
        return n // 2


class Child(Base):

    def __init__(self, parts: int) -> None:
        self.parts = parts

    def share(self, n: int) -> int:
        return self.half(n) // self.parts


c = Child(2)
assert c.share(12) == 3
