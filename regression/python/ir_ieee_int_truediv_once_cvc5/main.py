# int / int rounds the exact quotient once. Rounding a and b to floats first
# gives 3.645183896045958.
a: int = 2596871869076782021
b: int = 712411758400910397
assert a / b == 3.6451838960459577
assert -a / b == -3.6451838960459577
assert float(a) / float(b) == 3.645183896045958

# An int past 2**53 divided by a power of two, and exact quotients.
n: int = 2**53 + 1
assert n / 1 == 9007199254740992.0
assert n / 2 == 4503599627370496.0
assert n / n == 1.0
assert 7 / 2 == 3.5
