from datetime import datetime

moved = datetime(2020, 1, 31).replace(month=3)
assert moved.year == 2020 and moved.month == 3 and moved.day == 31
assert datetime(2020, 1, 31).replace(day=7).day == 7
