import numpy as np

ok_bool = True
try:
    np.nditer(np.array([True, False]), op_dtypes=["int8"], flags=["buffered"])
except TypeError:
    ok_bool = False
assert ok_bool

ok_widen = True
try:
    np.nditer(np.array([1, 2], dtype=np.uint8), op_dtypes=["int16"], flags=["buffered"])
except TypeError:
    ok_widen = False
assert ok_widen

refused_sign = False
try:
    np.nditer(np.array([1, 2], dtype=np.uint8), op_dtypes=["int8"], flags=["buffered"])
except TypeError:
    refused_sign = True
assert not refused_sign

refused_unsigned = False
try:
    np.nditer(np.array([1, 2]), op_dtypes=["uint64"], flags=["buffered"])
except TypeError:
    refused_unsigned = True
assert refused_unsigned

refused_float = False
try:
    np.nditer(np.array([1.5]), op_dtypes=["float32"], flags=["buffered"])
except TypeError:
    refused_float = True
assert refused_float
