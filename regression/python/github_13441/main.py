# #13441: a bytes literal of an imported module stays bytes.
from lib import X, Y
import lib

assert X[0] == 97
assert Y[1] == 100
assert lib.X[1] == 98
assert len(X) == 2
