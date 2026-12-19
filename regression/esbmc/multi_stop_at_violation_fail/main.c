_Bool nondet_bool(void);

int main(void)
{
  unsigned x = 0;
  while (nondet_bool())
  {
    x = (x + 1) % 4;
    __ESBMC_assert(x < 3, "x stays below 3");
  }
  return 0;
}
