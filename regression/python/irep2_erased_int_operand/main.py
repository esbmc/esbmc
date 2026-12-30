def dec(f):
    def wrapper(a, b):
        return f(a, b)

    return wrapper


def raw(a, b):
    return a + b


func = dec(raw)
assert func(1, 2) == 3
__ESBMC_assume(False)
func("a", "b")
