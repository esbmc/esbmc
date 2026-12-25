// C23 6.3.1.1p2: a shift of a _BitInt(N) runs at N bits.
unsigned _BitInt(7) nondet_b(void);
int main(void)
{
  unsigned _BitInt(7) v = 64;
  __ESBMC_assert((int)(v << 1) == 0, "wraps at 7 bits");
  __ESBMC_assert(((v << 1) >> 1) == 0, "the shifted-out bit is lost");

  unsigned _BitInt(7) n = nondet_b();
  __ESBMC_assert((int)(~(n << 1)) <= 127, "seven bits");

  int count = 1;
  __ESBMC_assert((int)(n << count) <= 126, "a wider count does not widen");

  signed _BitInt(7) s = -64;
  s >>= 6;
  __ESBMC_assert(s == -1, "arithmetic right shift");

  // A 3-bit count cannot represent the width 20 it is checked against.
  unsigned _BitInt(3) narrow = 7;
  unsigned _BitInt(20) w = 1;
  __ESBMC_assert((int)(w << narrow) == 128, "narrow count");

  __ESBMC_assert(
    (int)(((unsigned _BitInt(7))64) << 1) == 0, "constant cast wraps");
}
