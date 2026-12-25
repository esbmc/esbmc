# The callers pass an int, so the parameter cannot become a float on one path.
def halve_large(n: int) -> float:
    if n > 3:
        n /= 2
    return n


assert halve_large(5) == 2.5
