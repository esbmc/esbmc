int main(void)
{
  unsigned x = 0;
  while (x != 5)
    x++;
  __ESBMC_assert(x == 6, "the loop stops at 5");
  return 0;
}
