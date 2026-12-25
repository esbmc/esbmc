# The quotient overflows from (2 ** 1024 - 2 ** 970) * |m| on.
a = 2**400
limit = a * a * 2**224 - a * a * 2**170


def outcome(n: int, m: int) -> int:
    try:
        y = n / m
    except OverflowError:
        return 1
    except ZeroDivisionError:
        return 2
    return 0


def by_true(n: int) -> bool:
    try:
        y = n / True
    except OverflowError:
        return True
    return False


assert outcome(limit * 3, 3) == 1
assert outcome(limit * 3 - 1, 3) == 0
assert outcome(limit * 3, -3) == 1
assert outcome(1 - limit * 3, 3) == 0
assert outcome(limit, 0) == 2
assert outcome(limit * a, limit * a) == 0
assert outcome(1, limit) == 0
assert by_true(limit)
assert not by_true(limit - 1)
