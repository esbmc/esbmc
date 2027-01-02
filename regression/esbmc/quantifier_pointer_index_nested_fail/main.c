int main(void)
{
  int a[4] = {1, 1, 1, 0};
  int *p = a;
  int i = 0, j = 0;
  __ESBMC_assert(
    __ESBMC_forall(
      &i,
      !(i >= 0 && i < 2) ||
        __ESBMC_forall(&j, !(j >= 0 && j < 2) || p[i * 2 + j] == 1)),
    "a[3] is 0");
  return 0;
}
