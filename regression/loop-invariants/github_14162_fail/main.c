/* GitHub #14162: each call has its own argument. */
unsigned long nondet_ulong(void);
int a[8], b[8];

int *at(int *p, unsigned long i)
{
  return p + i;
}

int main(void)
{
  unsigned long n = nondet_ulong(), i = 0;
  __ESBMC_assume(n <= 8);
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
  {
    *at(a, i) = 0;
    *at(b, i) = 1;
    i++;
  }
  __ESBMC_assert(b[0] == 0, "b is written");
}
