# Every string starts with the empty one, and "ac" shares only its first
# character with "ab".
b: bool = nondet_bool()
prefix = "" if b else "ac"
assert "ab".startswith(prefix) == b
