b: bool = nondet_bool()
suffix = "b" if b else "a"
assert "ab".endswith(suffix) == b
# The suffix is longer than the string.
assert not "b".endswith("ab" if b else "cb")
