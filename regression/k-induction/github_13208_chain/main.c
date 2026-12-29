/* z depends on y and y on x, which is not proved; p and q prove each other. */
_Bool nondet_bool(void);

int main(void)
{
  int x = 0, y = 0, z = 0, p = 0, q = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(x < 10, "x below 10");
    __ESBMC_assert(y == 0, "y stays 0");
    __ESBMC_assert(z == 0, "z stays 0");
    __ESBMC_assert(p == 0, "p stays 0");
    __ESBMC_assert(q == 0, "q stays 0");
    if (y != 0)
      z = 1;
    if (x >= 10)
      y = 1;
    int t = p;
    p = q;
    q = t;
    x++;
  }
  return 0;
}
