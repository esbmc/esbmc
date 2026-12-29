def call(fn, v):
    return fn(v)


assert call(lambda x: x + 1, 41) == 42
assert call(lambda x: x + "!", "hi") == "hi!"
