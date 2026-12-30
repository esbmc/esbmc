class Plugin:

    def __init_subclass__(cls) -> None:
        assert False


class MyPlugin(Plugin):
    pass
