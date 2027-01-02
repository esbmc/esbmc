int main(void)
{
  int i, j;
  int a[4];
  a[0] = 1;
  a[1] = 1;
  _Bool r = __ESBMC_forall(
    &i, __ESBMC_forall(&j, !(i >= 0 && i < 2 && j == i) || a[j] == 1));
  __ESBMC_assert(r, "set");
  return 0;
}
