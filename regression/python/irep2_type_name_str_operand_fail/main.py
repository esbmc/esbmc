# Only an int operand: no 'str' name may be produced for it.
try:
    z = 3 - 4.5
except TypeError:
    pass

# CPython smoke check: every _fail test must exit non-zero.
assert False
