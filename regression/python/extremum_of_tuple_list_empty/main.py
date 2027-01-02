pairs = [(1, 2)]
pairs.pop()
try:
    max(pairs)
    assert False
except ValueError:
    pass
