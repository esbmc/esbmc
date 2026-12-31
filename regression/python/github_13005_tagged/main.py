# A method that may return a str or an int is read before the argument that
# rebinds the attribute holding it (#13005).
class M:

    def __init__(self, c: bool) -> None:
        self.n = 0
        if c:
            self.op = self.num
        else:
            self.op = self.text

    def num(self, a: int):
        return 7

    def text(self, a: int):
        return "x"

    def swap(self) -> int:
        self.op = self.text
        return 1

    def count(self) -> int:
        self.n += 1
        return self.n


m = M(True)
assert m.op(m.count()) == 7
assert m.op(m.swap()) == 7
assert m.op(m.count()) == "x"
assert m.n == 2
