# The parameter returned is still "abc".
def identity(x: str) -> str:
    return x


def rebound() -> str:
    s = "abc"
    r = identity(s)
    s = "xyz"
    assert s == "xyz"
    return r


assert rebound() == "xyz"
