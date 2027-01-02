a = 2**400
n = a * a * a
q, r = divmod(n, 2.0)
assert r != 0.0
