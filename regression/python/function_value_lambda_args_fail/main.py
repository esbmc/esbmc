def call(fn):
    return fn()


assert call(lambda: 1) == 1
assert call(lambda: "a") == "b"
