// y stays 0 only while x is below 10, so its proof may not outlive that claim.
_Bool nondet_bool(void);

int main(void)
{
  int x = 0, y = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(x < 10, "x below 10");
    __ESBMC_assert(y == 0, "y stays 0");
    if (x >= 10)
      y = 1;
    x++;
  }
  return 0;
}
