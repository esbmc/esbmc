def first_over(ages: dict[str, int], limit: int) -> str:
    for name in list(ages.keys()):
        if ages[name] > limit:
            return name
    return ""


assert first_over({"bob": 3, "al": 7}, 4) == "bob"
