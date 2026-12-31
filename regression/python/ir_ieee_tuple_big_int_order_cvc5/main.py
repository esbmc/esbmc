# Tuples order and compare their int components by exact value, whatever width
# each int is stored in.
def check(a: int, b: int) -> None:
    assert (a, b) == (2**70, 1)
    assert (a, b) != (2**70 + 1, 1)
    assert (a - 1, b) < (2**70, 1)
    assert (a, b) <= (2**70, 1)
    assert (a, b) > (2**70 - 1, 5)
    assert (a, True) >= (2**70, b)
    assert (a, True) < (2**70, b + 1)
    assert (-a, b) < (-1, 1)


check(2**70, 1)
