class C:

    def one(self) -> int:
        return 1

    @staticmethod
    def st(a: int, b: int) -> int:
        return a + b


c = C()
assert C.st(b=5, a=c.one()) == 7
