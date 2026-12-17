# Regression for #10357.
import random


def symbolic() -> None:
    n = random.randint(171, 171)
    assert "%02x" % n == "ac"


symbolic()
