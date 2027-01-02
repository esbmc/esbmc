_Bool nondet_bool(void);

int main(void)
{
  unsigned x = 0;
  while (nondet_bool())
  {
    x = x + 1;
    __ESBMC_assert(x < 3, "early: x stays below 3");
    if (x == 6)
      __ESBMC_assert(0, "deep: reached only after six iterations");
  }
  return 0;
}
