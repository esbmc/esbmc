int nondet_int(void);
int main(void)
{
  int a[5] = {1, 1, 1, 2, 1};
  int i = nondet_int();
  __ESBMC_assume(i == 0);
  int x = a[i + 1];
  int y = a[i + 1];
  __ESBMC_assert(__ESBMC_forall(&i, !(i >= 0 && i < 4) || a[i + 1] == x), "a[3] is 2");
  return 0;
}
