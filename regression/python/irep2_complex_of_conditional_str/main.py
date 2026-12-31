b: bool = nondet_bool()
s = "1+2j" if b else "3-4j"
z = complex(s)
if b:
    assert z.real == 1.0 and z.imag == 2.0
else:
    assert z.real == 3.0 and z.imag == -4.0
