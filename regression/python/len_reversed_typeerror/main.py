calls = [0]


def digits() -> list[int]:
    calls[0] += 1
    return [1, 2]


def measure(xs: list[int]) -> int:
    try:
        return len(reversed(xs))
    except TypeError:
        return -1


assert measure([1, 2]) == -1

raised = False
try:
    len(reversed(digits()))
except TypeError:
    raised = True
assert raised
assert calls[0] == 1

assert len(list(reversed([1, 2]))) == 2
