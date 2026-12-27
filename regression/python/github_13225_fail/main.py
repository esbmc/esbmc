# #13225: an augmented subscript stores to the item its index named before
# a walrus in the value rebinds the index.
i = 0
xs = [1, 2]
xs[i] += (i := 1)
assert xs[0] == 1
