# popitem() gives back the str a dict of str holds.
d: dict[str, str] = {"a": "xy"}
k, v = d.popitem()
assert k == "a"
assert len(v) == 2
assert v == "xz"
