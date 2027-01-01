_Bool nondet_bool(void);
int main(void)
{
  unsigned x = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(x != 21, "x is not 21");
    x = (x + 2) % 40;
  }
  return 0;
}
