# #13229: a str read ahead of a walrus keeps its value when a later assignment makes the variable a pointer.
s = "ab"
s = s + (s := "cd")
assert s == "abcd"

t = "ab"
r = t + (t := "cd")
t = t + "x"
assert r == "abcd" and t == "cdx"


def f() -> str:
    u = "ab"
    u = u + (u := "cd")
    return u


assert f() == "abcd"

g = "ab"


def bump() -> str:
    global g
    g = "cd"
    return "x"


g = g + bump()
assert g == "abx"
