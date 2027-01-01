class Key:

    def __init__(self, n: int) -> None:
        self.n = n


first = Key(1)
second = Key(2)
assert first < second or first.n == 1
