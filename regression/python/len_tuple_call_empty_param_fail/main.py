def first_len(dims):
    return len(dims[0])


assert first_len([tuple([]), tuple(["n"])]) == 0
assert first_len([tuple(["n", "m"]), tuple([])]) == 1
