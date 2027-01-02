# A call to a method or function defined later reads an argument before a later
# argument's call runs (#12994).
n = 1


class C:

    def __init__(self) -> None:
        self.n = 1

    def run(self) -> int:
        return self.later(self.n, self.t() + 0)

    def t(self) -> int:
        self.n += 1
        return self.n

    def later(self, a: int, b: int) -> int:
        return a * 10 + b


def bump() -> int:
    global n
    n += 1
    return n


def run() -> int:
    return later(n, bump() + 0)


def later(a: int, b: int) -> int:
    return a * 10 + b


assert C().run() == 12
assert run() == 12
