# #8090: a list of bytes holds no str.
assert [b"a", b"b"].count("a") == 0
