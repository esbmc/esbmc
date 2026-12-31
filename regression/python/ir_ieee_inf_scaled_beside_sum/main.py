import random

x = random.uniform(1e308, 1.7e308) * 10.0
h = x * 0.5
y = random.uniform(8.988465674311579e307, 8.988465674311579e307)
z = y + random.uniform(0.5, 0.5)
assert h > z
