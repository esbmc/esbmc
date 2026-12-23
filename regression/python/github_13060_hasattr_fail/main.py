# hasattr() finds a def named like a builtin in its module (#13060).
import lib

assert hasattr(lib, "abs")
assert not hasattr(lib, "ord")
assert not hasattr(lib, "abs")
