# Only an int operand: no 'bool' or 'float' name may be produced.
try:
    z = 3 - "a"
except TypeError:
    pass
