def f(s: str):
    l = ["a", "b", "c"]
    assert l.index(s) == 1
    assert l.index(s, 0, 3) == 1
    assert "b" in l
f("b")
