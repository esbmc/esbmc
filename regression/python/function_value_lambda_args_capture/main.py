def call(fn):
    return fn()


def outer(k):
    return call(lambda: k)


assert outer(1) == 1
assert outer("a") == "a"
