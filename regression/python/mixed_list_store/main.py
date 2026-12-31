xs = [1, "a", None]
xs[0] = "b"
assert xs[0] == "b"
xs[1] = 5
xs[2] = 3
assert xs[1] + xs[2] == 8
