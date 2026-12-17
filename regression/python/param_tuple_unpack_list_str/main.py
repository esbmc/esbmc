def part(t):
    i, u = t
    return str(u[i])


assert part((0, ["a", "b"])) == "a"
assert part((1, ["c", "d"])) == "d"
