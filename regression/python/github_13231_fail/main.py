# #13231: an operand of max()/min() is read before a later walrus rebinds it.
n = 5
assert max(n, n - (n := 7)) == 7
