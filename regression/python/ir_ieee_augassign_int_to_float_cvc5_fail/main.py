# 5 / 2 is 2.5, not 2.
def halve(n: int) -> float:
    n /= 2
    return n


assert halve(5) == 2
