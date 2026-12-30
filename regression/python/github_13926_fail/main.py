from datetime import datetime

moved = datetime(2020, 1, 31).replace(month=3)
assert moved.month == 3
assert moved.day == 30
