a: int = nondet_int()
b: int = nondet_int()
if 2**59 < b and b < 2**60 and 2**61 < a and a < 2**62:
    # Not for a = 2596871869076782021, b = 712411758400910397: the left side
    # rounds once, the right side three times.
    assert a / b == float(a) / float(b)
