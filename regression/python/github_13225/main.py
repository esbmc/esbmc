# #13225: an augmented subscript stores to the item its index named before
# a walrus in the value rebinds the index.
i = 0
xs = [1, 2]
xs[i] += (i := 1)
assert xs[0] == 2 and xs[1] == 2 and i == 1

d = {"a": 1, "b": 5}
k = "a"
d[k] += (k := "b") == "b"
assert d["a"] == 2 and d["b"] == 5
