int main(void)
{
  unsigned x = 0;
  while (x < 3)
  {
    x = x + 1;
    __ESBMC_assert(x <= 3, "x stays at most 3");
  }
  __ESBMC_assert(x == 3, "x ends at 3");
  return 0;
}
