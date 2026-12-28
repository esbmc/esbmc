f = lambda x: x + 1
show = lambda x: str(x)
add = lambda x, y: x + y
n: int = 9007199254740991

# The parameter holds the int the expression gives, not a float.
assert f(2**53) == 9007199254740993
assert f(-9007199254740994) == -9007199254740993
assert f(n + 1) == 9007199254740993
assert add(n * 1, 2) == 9007199254740993
assert show(-3) == "-3"

# These arguments are floats in CPython.
assert f(7 / 2) == 4.5
assert f(2 ** -1) == 1.5
assert f(-1.5) == -0.5

# An int annotation does not make the stored value an int.
half: int = 7 / 2
assert f(half + 1) == 5.5
