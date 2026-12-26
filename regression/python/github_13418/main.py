# #13418: a global of an imported module is read before a later argument
# rebinds it.
import lb


def f(a: int, b: int) -> int:
    return a * 10 + b


def g(h, b: int) -> int:
    return h() + b


assert f(lb.n, len([lb.t() for i in range(1)])) == 1
assert g(lb.t, len([lb.t() for i in range(1)])) == 4
assert lb.n == 3
