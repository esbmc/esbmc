# Past the 8 elements the builder unrolls, a larger bound still reaches its top.
x = nondet_list()
assert len(x) <= 11
