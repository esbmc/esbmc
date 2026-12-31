# #12704: setdefault(k) stores and returns None, which is not 0.
d = {"a": 1}
assert d.setdefault("b") == 0
