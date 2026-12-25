f = lambda x: x + 1

# 2**53 + 1 is an int in CPython; a float would round it to 2**53.
assert f(2**53) == 9007199254740992
