int main(void)
{
  int a[2];
  int *p = a;
  int i = 0;
  __ESBMC_assume(__ESBMC_forall(&i, !(i >= 0 && i < 2) || p[i] == 1));
  __ESBMC_assert(a[1] == 1, "assumed for every element");
  return 0;
}
