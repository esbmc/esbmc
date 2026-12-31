ages = {"ann": 4}
same = ages or {"bob": 5, "eve": 6}
assert len(same) == 2
