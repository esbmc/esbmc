# The decorator returns `inner` or `g`; the factory is inlined at the decoration (#10371).
def factory(replace):
    def dec(f):
        if replace:
            return inner
        return f

    def inner():
        return 42

    return dec


replace = nondet_bool()


@factory(replace)
def g():
    return "Hello"


a = g()
if replace:
    assert a == 42
else:
    assert a == "Hello"
