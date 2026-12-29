# A str operand, array or pointer valued, is named 'str' by
# type_handler::get_python_type_name.
def f(s: str):
    try:
        x = s - 1
    except TypeError:
        pass


a = "ab"
try:
    y = a - 2.5
except TypeError:
    pass

f("c")
