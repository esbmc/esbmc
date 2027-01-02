int main(void)
{
  int i = 0;
  int a[4] = {1, 1, 2, 1};
  __ESBMC_assert(__ESBMC_forall(&i, !(i >= 0 && i < 4) || a[i] == 1), "a[2] is 2");
  return 0;
}
