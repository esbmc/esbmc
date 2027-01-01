ages = {"bob": 7, "al": 3}
names = sorted(ages)
assert names == ["al", "bob"]
assert max(ages.keys()) == "bob"

weights = {1.5: 7, 0.5: 3}
order = sorted(weights.keys(), reverse=True)
assert order[1] == 0.5
