void f(int *p)
{
  __ESBMC_requires(p != 0);
  __ESBMC_ensures(1);
}
int main(void)
{
  int a[2] = {0, 0};
  f(a);
  assert(a[1] == 0);
  return 0;
}
