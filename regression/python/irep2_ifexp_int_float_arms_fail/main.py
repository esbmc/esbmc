# The float arm keeps its value: 2.5 is not 1.
c = nondet_bool()
assert (1 if c else 2.5) == 1
