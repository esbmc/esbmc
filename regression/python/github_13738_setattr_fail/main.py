class Settings:

    def __setattr__(self, name: str, value: int) -> None:
        assert False


settings = Settings()
settings.size = 6
