# 2 ** 1024 - 2 ** 970 is the least int CPython refuses to convert to a float.
a = 2**400
limit = a * a * 2**224 - a * a * 2**170
y = float(limit)
assert y > 0.0
