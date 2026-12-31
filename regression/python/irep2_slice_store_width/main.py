# A mixed list's slice store copies whole elements, not their low bytes.
a = [1, 2.5, 3, 4]
a[1:3] = [2**40, 8]
assert a[1] == 2**40
assert a[3] == 4
