def pairs(l):
    result = []
    for x in range(len(l) - 1):
        rest = l[x + 1:]
        for y in rest:
            result.append((l[x], y))
    return result


def tail_len(l, c: bool) -> int:
    if c:
        rest = l[1:]
        return len(rest)
    return 0


ps = pairs([1, 2, 3])
assert len(ps) == 3
assert ps[2][1] == 3
assert tail_len([1, 2, 3], True) == 2
assert tail_len([1, 2, 3], False) == 0
