# The mean is 1.5; an int return slot would give 1.
def mean(xs: list[int]):
    total = 0
    for v in xs:
        total += v
    total /= len(xs)
    return total


assert mean([1, 2]) == 1
