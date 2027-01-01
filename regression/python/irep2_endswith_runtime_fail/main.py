b: bool = nondet_bool()
suffix = "b" if b else "a"
assert "ab".endswith(suffix)
