# #8090: a slice of bytes is bytes, unequal to a str and equal to the bytes.
assert b"xyz".upper()[0:1] != "X"
assert b"xyz".upper()[0:2] == b"XY"
