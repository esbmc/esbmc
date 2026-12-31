class tuple_pair:
    def __init__(self, a: int, b: int):
        self.a: int = a
        self.b: int = b

    def __getitem__(self, i: int) -> int:
        return 9


p = tuple_pair(3, 4)
assert p[0] == 9
