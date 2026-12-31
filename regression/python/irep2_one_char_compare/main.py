b: bool = nondet_bool()
s = "a" if b else "ab"
assert (s == "a") == b
assert s != "b"
