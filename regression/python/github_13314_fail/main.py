# #13314: a call through a dict of annotated int and str functions gives the int.
def one(x: int) -> int:
    return x + 1


def text(x: int) -> str:
    return "a"


ops = {"i": one, "s": text}


def swap() -> None:
    ops["i"] = text


r = ops["i"](4)
assert r == 6
