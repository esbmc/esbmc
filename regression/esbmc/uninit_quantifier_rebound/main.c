int main(void)
{
  int i;
  int a[4];
  a[1] = 1;
  a[3] = 1;
  _Bool r = __ESBMC_forall(
    &i, i != 3 || (__ESBMC_exists(&i, i == 1 && a[i] == 1) && a[i] == 1));
  __ESBMC_assert(r, "set");
  return 0;
}
