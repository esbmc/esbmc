_Bool nondet_bool(void);
int main(void)
{
  int x = 0, y = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(x < 4, "x below 4");
    __ESBMC_assert(y == 0, "y stays 0");
    if (x >= 4)
      y = 1;
    x++;
  }
  return 0;
}
