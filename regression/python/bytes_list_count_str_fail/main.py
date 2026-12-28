# #8090: a list of bytes holds no str, so the count is 0.
assert [b"a", b"b"].count("a") == 1
