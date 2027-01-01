class Counter:

    def total(self) -> int:
        return self.add(1) + self.add(2, step=10) + self.add(3, scale=2)

    def below(self) -> float:
        return self.shift() + self.shift(offset=+2)

    def label(self) -> str:
        return self.name()

    def add(self, value: int, step: int = 5, *, scale: int = 1) -> int:
        return (value + step) * scale

    def shift(self, offset: int = -1, by: float = -0.5) -> float:
        return offset + by

    def name(self, text: str = "ab") -> str:
        return text


counter = Counter()
assert counter.label() == "ab"
assert counter.below() == 0
assert counter.total() == 34
