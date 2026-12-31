# The haystack is one of two strings, so membership compares it character by
# character with the two-character needle.
b: bool = nondet_bool()
s = "xab" if b else "axb"
assert ("ab" in s) == b
