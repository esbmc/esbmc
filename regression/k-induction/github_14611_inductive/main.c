_Bool nondet_bool(void);

int main(void)
{
  unsigned x = 0, y = 0;
  while (nondet_bool())
  {
    x = (x + 1) % 4;
    y = y ? 0 : 1;
    __ESBMC_assert(x != 2, "x is not 2");
    __ESBMC_assert(y <= 1, "y is at most 1");
  }
  return 0;
}
