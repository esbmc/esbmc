# #12707: {1: True} equals {1: 1}, so the assertion fails.
a = {1: True}
b = {1: 1}
assert a != b
