def g():
    try:
        from lib import f
    except ImportError:

        def f():
            return 1

    return f()


assert g() == 1
