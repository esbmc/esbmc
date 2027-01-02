int main(void)
{
  int a[2] = {0, 1};
  int *p = a;
  int i = 0;
  __ESBMC_assert(
    __ESBMC_exists(&i, i >= 0 && i < 2 && p[i] == 1), "a[1] is 1");
  return 0;
}
