values = [1, 2]
base = (v for v in values)
doubled = (2 * v for v in base)
values.append(3)
assert sum(doubled) == 6
