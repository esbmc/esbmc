def power(x: float) -> float:
    return 2**x


raised = False
try:
    power(5000.0)
except OverflowError:
    raised = True
assert raised
assert power(3.0) == 8.0
