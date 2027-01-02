# An unannotated target takes the int type a lambda returns; a double would
# round this value.
inc = lambda n: n + 1
x = inc(9007199254740992)
assert x == 9007199254740993
assert isinstance(x, int)
