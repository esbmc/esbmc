int main(void)
{
  int i = 0, j = 0;
  int a[4];
  a[0] = 1;
  _Bool r = __ESBMC_forall(
    &i, __ESBMC_forall(&j, !(i >= 0 && i < 2 && j == i) || a[j] == 1));
  return r;
}
