int main(void)
{
  int a[2] = {1, 0};
  int *p = a;
  int i = 0;
  void *q = &i;
  __ESBMC_assert(
    __ESBMC_forall(q, !(i >= 0 && i < 2) || p[i] == 1), "a[1] is 0");
  return 0;
}
