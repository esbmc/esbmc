def first_over(ages: dict[str, int], limit: int) -> str:
    for name in list(ages.keys()):
        if ages[name] > limit:
            return name
    return ""


def first_value(votes: dict[int, int]) -> int:
    keys = list(votes)
    first = keys[0]
    return votes[first]


assert first_over({"bob": 3, "al": 7}, 4) == "al"
assert first_value({4: 7, 5: 3}) == 7
