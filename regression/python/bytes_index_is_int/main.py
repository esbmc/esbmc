# #8090: an item of bytes is an int.
assert b"abc".upper()[0] == 65
assert min(b"cba") == 97
