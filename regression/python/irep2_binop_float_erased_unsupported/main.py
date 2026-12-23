# github_10234_conflicting_member_lists_unsupported with the operands swapped:
# the lists hold ints in one tuple and floats in the other.
P = []
P.append(([1, 2], 3.0))
P.append(([1.5, 2.5], 3.0))
s = 0.0
for ([x, y], m) in P:
    s += m * x
assert s == 7.5
