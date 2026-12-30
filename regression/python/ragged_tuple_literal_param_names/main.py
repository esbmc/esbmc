def lookup_all(sizes, dims):
    out = []
    for core in dims:
        for name in core:
            out.append(sizes[name])
    return out


assert lookup_all({"n": 3, "m": 4}, [("n", ), (), ("m", "n")]) == [3, 4, 3]
