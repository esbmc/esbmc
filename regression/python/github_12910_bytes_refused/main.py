# A walrus binding bytes of another length changes the argument's storage (#12910).
def first(a: bytes, b: bytes) -> int:
    return a[0]


def h() -> int:
    s = b"ab"
    return first(s, (s := b"yzw"))


assert h() == 97
