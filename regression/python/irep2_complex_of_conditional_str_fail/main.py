b: bool = nondet_bool()
s = "1+2j" if b else "3-4j"
z = complex(s)
assert z.real != 3.0 or z.imag != -4.0
