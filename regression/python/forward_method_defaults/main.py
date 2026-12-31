class Counter:

    def total(self) -> int:
        return self.add(1) + self.add(2, step=10) + self.add(3, scale=2)

    def label(self) -> str:
        return self.name()

    def add(self, value: int, step: int = 5, *, scale: int = 1) -> int:
        return (value + step) * scale

    def name(self, text: str = "ab") -> str:
        return text


counter = Counter()
assert counter.label() == "ab"
assert counter.total() == 34
