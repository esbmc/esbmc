# "axb" holds "a" and "b", but not next to each other.
b: bool = nondet_bool()
s = "xab" if b else "axb"
assert "ab" in s
