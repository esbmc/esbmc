left = {1, 2}
assert len(left.symmetric_difference([2, 2, 3, 3])) == 2
both = left.symmetric_difference([1, 4, 4])
assert len(both) == 2
assert 2 in both and 4 in both and 1 not in both
assert len(left.symmetric_difference({2, 3})) == 2
