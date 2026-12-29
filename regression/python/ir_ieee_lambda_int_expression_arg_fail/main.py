f = lambda x: x + 1

# A float would round 2**70 + 1 to 2**70.
assert f(2**70) == 2**70
