# A str parameter is not a numpy array parameter: an unused list argument is
# not refused.
def ignore(t: str) -> int:
    return 3


assert ignore(["a"]) == 4
