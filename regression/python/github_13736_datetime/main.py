from datetime import datetime


def refused(year: int, month: int, day: int, hour: int = 0) -> bool:
    try:
        datetime(year, month, day, hour)
    except ValueError:
        return True
    return False


assert refused(2020, 2, 30) and not refused(2020, 2, 29)
assert refused(2021, 2, 29) and refused(1900, 2, 29) and not refused(2000, 2, 29)
assert refused(2020, 4, 31) and not refused(2020, 12, 31)
assert refused(0, 1, 1) and refused(2020, 13, 1) and refused(2020, 1, 1, 24)

last = datetime(2020, 1, 31)
replaced = False
try:
    last.replace(month=2)
except ValueError:
    replaced = True
assert replaced
