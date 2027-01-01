# A parameter named like the function the test calls keeps its argN name.
def check(check: int) -> None:
    assert check != 3


check(nondet_int())
