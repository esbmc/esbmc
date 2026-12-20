unsigned nondet_uint(void);
int main(void)
{
  unsigned n = nondet_uint(), i = 0, s = 0;
  while (i < n)
  {
    __ESBMC_assert(s == i, "inside");
    ++i;
    s += (i != 5);
  }
  __ESBMC_assert(s == n, "after");
}
