int main(void)
{
  int i, j = 0;
  for (i = 0; i < 3; i++)
  {
    __ESBMC_assert(i != 1, "i is not 1");
    j += 2;
  }
  __ESBMC_assert(j != 6, "j is not 6");
  return 0;
}
