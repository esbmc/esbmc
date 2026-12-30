ages = {"z": 5}
either = ages or {"z": 3}
age = either["z"]
assert age != 5
