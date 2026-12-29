def pairs(l):
    result = []
    for x in range(len(l) - 1):
        rest = l[x + 1:]
        for y in rest:
            result.append((l[x], y))
    return result


ps = pairs([1, 2, 3])
assert ps[2][1] == 2
