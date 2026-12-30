# Two equal ints this large may be one object or two, so ESBMC refuses.
x = 2**70
y = 2**70
assert x is y
