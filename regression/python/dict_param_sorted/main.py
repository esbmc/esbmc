def first_name(ages: dict[str, int]) -> str:
    names = sorted(ages)
    return names[0]


def lowest(ages: dict[str, int]) -> int:
    names = sorted(ages.keys())
    first = names[0]
    return ages[first]


assert first_name({"bob": 7, "al": 3}) == "al"
assert lowest({"bob": 7, "al": 3}) == 3
