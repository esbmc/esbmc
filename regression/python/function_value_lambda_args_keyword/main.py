def call(fn, v):
    return fn(v)


assert call(fn=lambda x: x + 1, v=41) == 42
assert call(lambda x: x + "!", "hi") == "hi!"
assert sorted([3, 1, 2], key=lambda x: -x) == [3, 2, 1]
