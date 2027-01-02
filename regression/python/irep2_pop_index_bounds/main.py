# pop(i) at and next to both ends of a list, and of an empty one.
def outcome(xs: list[int], i: int) -> int:
    try:
        xs.pop(i)
    except IndexError as e:
        return 1 if str(e) == "pop from empty list" else 2
    return 0


i: int = nondet_int()
__ESBMC_assume(i >= -3 and i <= 2)
assert outcome([1], i) == (2 if i < -1 or i > 0 else 0)
empty: list[int] = []
assert outcome(empty, i) == 1
