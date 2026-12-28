# `last = n` was converted while n was an int, so it would truncate the 2.5 that
# n holds in the second iteration.
n = 5
last = 0
k = 0
while k < 2:
    last = n
    n /= 2
    k += 1
assert last == 2.5
