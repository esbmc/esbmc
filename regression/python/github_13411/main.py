# A function that rebinds the global changes it only when it runs.
s = "ab"
n = 3


def rebind() -> None:
    global s, n
    s = "xy"
    n = 5


r = s
assert r == "ab"
assert s == "ab"
assert "a" in s
assert s + "z" == "abz"
assert s.strip() == "ab"
assert f"{n}" == "3"
rebind()
assert r == "ab"
assert s == "xy"
assert "x" in s
assert f"{n}" == "5"


def outer() -> None:
    t = "ab"

    def inner() -> None:
        nonlocal t
        t = "xyz"

    assert t == "ab"
    inner()
    assert t == "xyz"
    assert len(t) == 3


outer()
