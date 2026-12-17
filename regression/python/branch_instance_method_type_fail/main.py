class Base:
    def func(self):
        return "Hello"


def run(c: bool) -> None:
    if c:
        y = 1
    else:
        z = Base()
        w = z.func()
        w + 1


run(False)
