int main(void)
{
  int i;
  for (i = 0; i < 3; i++)
  {
    __ESBMC_assert(i != 1, "i is not 1");
    __ESBMC_assert(i != 2, "i is not 2");
  }
  return 0;
}
