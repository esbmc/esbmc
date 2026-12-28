# The total is 2.0; keeping `total` an int truncates each step and gives 1.
total = 0
for v in [0.5, 1.5]:
    total += v
assert total == 1
