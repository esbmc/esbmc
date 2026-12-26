# #13441: a bytes literal of an imported module stays bytes.
from lib import X

assert X[0] != 97
