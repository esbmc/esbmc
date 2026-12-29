// &x[20] and &v[i] cannot be evaluated at the loop head.
int main(void)
{
  int x[2] = {4, 4}, i = 0;
  const int *p = &x[1], *last = p;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  __ESBMC_loop_invariant(p == &x[0] || p == &x[1]);
  while (i < 3)
  {
    int v[i + 1];
    v[i] = 4;
    last = &v[i];
    __ESBMC_assert(*p == *last, "equal");
    if (i > 5)
      p = &x[20];
    else
      p = &x[i % 2];
    i++;
  }
}
