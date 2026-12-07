# #11175: the violated assertion is inside check, so the generated test
# still calls check with the counterexample value.
def check(x: int) -> None:
    assert x != 3


x = nondet_int()
check(x)
