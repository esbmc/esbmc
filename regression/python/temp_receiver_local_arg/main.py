class Escala:

    def dobro(self, x):
        return x * 2.0


def main(v: float):
    fp = 0.8
    assert Escala().dobro(fp) > 1.5
    assert Escala().dobro(v) == v * 2.0
    k, w = 1, 0.25
    assert Escala().dobro(w) == 0.5


main(0.75)
