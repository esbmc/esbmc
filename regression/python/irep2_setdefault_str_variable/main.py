def fill(d: dict[str, str], s: str) -> str:
    d.setdefault("k", s)
    return d["k"]


b: bool = nondet_bool()
d: dict[str, str] = {}
if b:
    r = fill(d, "xy")
else:
    r = fill(d, "hz")
assert (r == "xy") == b
