class Base:
    def func(self):
        return 41

    def name(self):
        return "b"


class Sub(Base):
    def func(self):
        return "x"


def run(c: bool) -> None:
    if c:
        z = Base()
        w = z.func()
        assert w + 1 == 42
        n = z.name()
        assert n + "!" == "b!"
    else:
        s: Base = Sub()
        t = s.func()
        assert t == "x"


run(True)
run(False)
z = Base()
w = z.func()
assert w + 1 == 42
