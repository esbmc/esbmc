# #13231: an operand of max()/min() is read before a later walrus rebinds it.
n = 5
assert max(n, n - (n := 7)) == 5
m = 5
assert min(m, (m := 2) + 10) == 5
k = 1
assert max(k, k, (k := 9)) == 9
