def first_name(ages: dict[str, int]) -> str:
    names = sorted(ages)
    return names[0]


assert first_name({"bob": 7, "al": 3}) == "bob"
