dims = [tuple([1]), tuple([2, 3])]
assert (2, 3) in dims
assert (1, ) in dims
assert (3, 2) not in dims
