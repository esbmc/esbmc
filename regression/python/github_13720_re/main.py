import re

assert not re.match("a", "b")
assert re.match("a", "ab")
assert re.match("", "b")
assert re.fullmatch("(a|b)c*", "acc")
assert not re.fullmatch("(a|b)c*", "abb")
assert re.match("(a|b)c*", "abb")
assert not re.fullmatch(".b", "abc")
assert re.match(".b", "abc")
