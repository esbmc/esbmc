ages = {"z": 5}
either = ages or {"z": "none"}
age = either["z"]
assert age != 5
