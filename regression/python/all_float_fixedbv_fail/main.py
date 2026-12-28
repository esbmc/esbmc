# all() takes a float for true whatever its value under --fixedbv.
def every(x: float) -> bool:
    return all((x, 1))


assert every(0.0)
