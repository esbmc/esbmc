def size(stop: float) -> int:
    return len(range(stop))


n = 0
try:
    n = size(3.0)
except ValueError:
    pass
