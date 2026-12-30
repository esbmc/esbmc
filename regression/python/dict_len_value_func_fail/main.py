def lengths(words: list[str]) -> int:
    d = {}
    for w in words:
        d[w] = len(w)
    return d["abc"] - d["a"]


assert lengths(["abc", "a"]) == 3
