dims = [tuple([1]), tuple([2, 3]), tuple([1])]
assert dims.index((2, 3)) == 1
assert dims.count((1, )) == 1
