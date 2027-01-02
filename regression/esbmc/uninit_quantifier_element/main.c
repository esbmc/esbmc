int main(void)
{
  int i;
  int a[4];
  a[0] = 1;
  a[1] = 1;
  _Bool r = __ESBMC_forall(&i, !(i >= 0 && i < 2) || a[i] == 1);
  __ESBMC_assert(r, "set");
  return 0;
}
