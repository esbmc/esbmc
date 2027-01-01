def oldest() -> str:
    ages = {"bob": 7, "al": 3, "eve": 9}
    return max(ages, key=ages.get)


votes = {1: 5, 2: 9, 3: 7}

assert oldest() == "eve"
assert max(votes, key=votes.get) == 2
assert min(votes, key=lambda v: -v) == 3
assert sorted(votes, key=votes.get) == [1, 3, 2]
assert sorted(votes, key=votes.__getitem__) == [1, 3, 2]
