int main(void)
{
  int i, v = 1;
  int *p = &v;
  int z = *p + 1;
  _Bool q = __ESBMC_forall(&i, *p + 1 == 2);
  p = 0;
  __ESBMC_assert(p == 0 || *p + 1 > 0, "p is not read");
  return 0;
}
