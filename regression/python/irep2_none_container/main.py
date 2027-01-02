x = None
try:
    b = 1 in x
    assert False
except TypeError:
    b = True
assert b
