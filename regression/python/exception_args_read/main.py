e = Exception("x")
assert e.args[0] == "x"
assert len(e.args) == 1
assert e.args == ("x", )

v = ValueError("bad")
assert v.args[0] == "bad"


def f() -> None:
    k = KeyError("k")
    assert k.args[0] == "k"


f()
