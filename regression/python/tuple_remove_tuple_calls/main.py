dims = [tuple([1]), tuple([2, 3])]
dims.remove((2, 3))
assert len(dims) == 1
assert dims[0] == (1, )
