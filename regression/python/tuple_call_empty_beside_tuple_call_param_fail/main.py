def lookup_all(sizes, dims):
    out = []
    for core in dims:
        for name in core:
            out.append(sizes[name])
    return out


assert lookup_all({"n": 3}, [tuple(["n"]), tuple([])]) == [3]
assert lookup_all({"n": 3}, [tuple([]), tuple(["n"])]) == [3, 3]
