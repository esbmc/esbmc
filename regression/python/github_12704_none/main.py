# #12704: pop and setdefault give a None default back as None, not as 0.
d = {"a": 1}
assert d.pop("x", None) is None
assert d.pop("x", None) != 0
assert d.pop("a", None) == 1
r = d.setdefault("b")
assert r is None
assert r != 0
assert "b" in d
assert d.setdefault("c", None) is None
assert len(d) == 2

f = {"a": 1.5}
assert f.setdefault("b") is None
assert f.setdefault("a") == 1.5
assert f.pop("x", None) is None

s = {"a": "s"}
s.setdefault("b")
assert len(s) == 2
assert "b" in s
