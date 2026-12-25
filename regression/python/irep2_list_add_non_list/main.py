xs = [1]
try:
    ys = xs + 1
    assert False
except TypeError:
    pass
