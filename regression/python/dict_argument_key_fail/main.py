votes = {1: 5, 2: 9, 3: 7}

assert max(votes, key=votes.get) == 3
