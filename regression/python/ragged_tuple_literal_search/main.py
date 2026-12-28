dims = [(1, ), (2, 3), (1, )]
assert (2, 3) in dims
assert dims.index((2, 3)) == 1
assert dims.count((1, )) == 2
dims.remove((2, 3))
assert len(dims) == 2
