int main(void)
{
  int i = 0;
  __ESBMC_assert(__ESBMC_forall(&i, !(i >= 0 && i < 10) || i + 1 != 5), "i is 4");
  return 0;
}
