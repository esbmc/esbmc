s = "abc"
t = "xyz"


def f(x: str) -> bool:
    global s
    s = t
    return x == "xyz"


assert f(s)
