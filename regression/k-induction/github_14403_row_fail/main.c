unsigned nondet_uint(void);
int main(void)
{
  unsigned x = 0;
  while (nondet_uint())
  {
    x += 2;
    __ESBMC_assert(x % 2 == 0, "x even");
    __ESBMC_assert(x != 6, "x not 6");
  }
  return 0;
}
