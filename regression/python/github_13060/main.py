# A def named like a builtin is what a call through its module runs (#13060).
import again
import lib
import lib as other


def shadowed(lib: list[int]) -> int:
    return len(lib)


assert lib.abs(-3) == 7
assert other.abs(-3) == 7
assert again.abs(-3) == 7
assert abs(-3) == 3
assert shadowed([1, 2]) == 2
