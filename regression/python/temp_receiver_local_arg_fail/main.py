class Escala:

    def dobro(self, x):
        return x * 2.0


def main():
    fp = 0.8
    assert Escala().dobro(fp) > 1.7


main()
