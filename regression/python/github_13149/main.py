xs = [1]
u = (xs, 0)
xs.append(2)
assert u == ([1, 2], 0)
assert u != ([1], 0)
assert ([3], "a") == ([3], "a")
