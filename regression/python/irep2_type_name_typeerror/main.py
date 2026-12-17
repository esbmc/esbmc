# The operand type names in the TypeError message come from
# type_handler::get_python_type_name.
try:
    x = True - "a"
except TypeError:
    pass

try:
    y = 2.5 - "a"
except TypeError:
    pass

try:
    z = 3 - "a"
except TypeError:
    pass
