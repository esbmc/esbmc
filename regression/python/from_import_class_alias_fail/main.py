from box import Box as B

b = B(3)
assert isinstance(b, B)
assert b.v != 3
