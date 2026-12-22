# A str argument cannot be copied ahead of the call here (#12773).
s = "ab"


def t() -> int:
    global s
    s = "yz"
    return 1


def same(a: str, b: int) -> bool:
    return a == "ab"


checks = {"same": same}
i = 0
assert 0 <= i <= checks["same"](s, t() + 0)
