dims = [tuple([2, 3]), tuple([1]), tuple([2])]
dims.sort()
assert dims[0] == (1, )
assert len(dims[1]) == 2
