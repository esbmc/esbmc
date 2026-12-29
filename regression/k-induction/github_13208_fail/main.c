/* y stays 0 only while x < 10 does, which no k-step here proves. */
_Bool nondet_bool(void);

int main(void)
{
  int x = 0, y = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(x != 2, "x is not 2");
    __ESBMC_assert(x < 10, "x below 10");
    __ESBMC_assert(y == 0, "y stays 0");
    if (x >= 10)
      y = 1;
    x++;
  }
  return 0;
}
