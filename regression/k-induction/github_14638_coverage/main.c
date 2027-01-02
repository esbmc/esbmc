int main(void)
{
  int i = 0;
  while (i < 3)
  {
    __ESBMC_assert(i != 2, "i is not 2");
    i++;
  }
  __ESBMC_assert(i < 3, "i is below 3");
  return 0;
}
