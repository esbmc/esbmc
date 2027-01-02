# A parameter named like the function the test calls keeps its argN name.
def check(check: float) -> None:
    assert check != 3.0


check(nondet_float())
