# popitem() and pop() give back the str a dict of str holds.
d: dict[str, str] = {"a": "xy"}
k, v = d.popitem()
assert k == "a"
assert v == "xy"

e: dict[str, str] = {"b": "pq", "c": "r"}
assert e.pop("b") == "pq"
