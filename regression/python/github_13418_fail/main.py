# #13418: a global of an imported module is read before a later argument
# rebinds it.
import lb


def f(a: int, b: int) -> int:
    return a * 10 + b


assert f(lb.n, len([lb.t() for i in range(1)])) == 11
