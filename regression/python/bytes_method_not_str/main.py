# #8090: bytes folds give bytes, unequal to a str and equal to the bytes.
assert b"x".strip() != "x"
assert b"abc".upper() == b"ABC"
assert b"ab".upper() * 0 == b""
