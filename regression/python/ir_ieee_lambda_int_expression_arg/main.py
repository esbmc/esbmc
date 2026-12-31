f = lambda x: x + 1
square = lambda x: x * x
n: int = 2**65

assert f(2**70) == 1180591620717411303425
assert f(n + 1) == 36893488147419103234
assert square(-(2**40)) == 2**80
assert f(1 + 1) == 3
