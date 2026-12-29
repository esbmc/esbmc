# Imports from modules of like names, and into a global, keep their value (#13061).
from a.b import x
from a_b import x as z
from other import change

y = 0


def load() -> None:
    global y
    from a.b import x as y


load()
change()
assert x == 1
assert y == 1
assert z == 10
