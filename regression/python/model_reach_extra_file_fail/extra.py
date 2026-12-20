# The harness passes this file first, so it is the entry: it imports math and
# never names gcd, which only the further file, main.py, calls.
import math

assert math.ulp(8.0) == 1.7763568394002505e-15
