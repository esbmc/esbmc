_Bool nondet_bool(void);
int main(void)
{
  unsigned x = 0, y = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(y != 3, "y is not 3");
    y = x;
    x = (x == 2) ? 0 : x + 1;
  }
  return 0;
}
