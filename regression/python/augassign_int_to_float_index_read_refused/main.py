# n is 1.5 in the second iteration, which CPython refuses as an index.
values = [0, 0, 0, 0]
raised = False
n = 3
try:
    for i in range(2):
        values[n] = 1
        n /= 2
except TypeError:
    raised = True
assert raised
