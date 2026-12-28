a = 2**400
n = a * a * a
caught = False
try:
    q, r = divmod(n, 2.0)
except OverflowError:
    caught = True
assert caught
assert divmod(7, 2.0) == (3.0, 1.0)
