# #13221: a walrus in a later term of a chained comparison runs only if the pairs before it hold.
n = 1
r = 5 < n < (n := 9)
assert n == 9
