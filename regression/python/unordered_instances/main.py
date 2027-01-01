class Key:

    def __init__(self, n: int) -> None:
        self.n = n


def refused(way: int) -> bool:
    keys = [Key(1), Key(2)]
    try:
        if way == 0:
            sorted(keys)
        elif way == 1:
            keys.sort()
        elif way == 2:
            min(keys)
        elif way == 3:
            max(keys)
        elif way == 4:
            keys[0] < keys[1]
        elif way == 5:
            Key(1) >= 3
    except TypeError:
        return True
    return False


assert refused(0) and refused(1) and refused(2)
assert refused(3) and refused(4) and refused(5)
assert not refused(6)

one = [Key(1)]
assert len(sorted(one)) == 1
one.sort()
assert one[0].n == 1
assert Key(1) != Key(1)
