class Foo:
    pass


def f(c: bool) -> bool:
    x = [1]
    if c:
        x = Foo()
    return hasattr(x, "append")


assert f(True)
