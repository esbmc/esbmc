# #13228: a walrus in the argument of len() runs once, after the operands before it are read.
def f(s: str) -> int:
    return len(s + (s := "xyz"))


def g(s: str) -> int:
    return len((s + (s := "xyz")).upper())


assert f("ab") == 5
assert g("ab") == 5
s = "ab"
n = len(s + (s := "xyz"))
assert n == 5 and s == "xyz"
