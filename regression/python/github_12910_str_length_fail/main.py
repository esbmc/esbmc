# The walrus may bind a str of another length than the argument's (#12910).
def is_ab(a: str, b: str) -> bool:
    return a == "ab"


def longer() -> bool:
    s = "ab"
    return is_ab(s, (s := "yzw"))


def shorter() -> bool:
    s = "ab"
    return is_ab(s, (s := "y"))


assert not longer()
assert shorter()
s = "ab"
assert is_ab(s, (s := "yzw"))
assert s == "yzw"
