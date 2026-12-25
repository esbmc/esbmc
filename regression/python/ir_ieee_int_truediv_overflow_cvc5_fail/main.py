# The quotient overflows from (2 ** 1024 - 2 ** 970) * |m| on.
a = 2**400
limit = a * a * 2**224 - a * a * 2**170
y = limit * 3 / -3
assert y < 0.0
