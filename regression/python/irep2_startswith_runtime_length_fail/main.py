b: bool = nondet_bool()
prefix = "" if b else "ac"
assert "ab".startswith(prefix)
