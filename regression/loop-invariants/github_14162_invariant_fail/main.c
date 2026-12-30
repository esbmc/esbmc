/* GitHub #14162: the pointer a call returned breaks the invariant. */
unsigned long nondet_ulong(void);
int a[8];

int *at(int *p, unsigned long i)
{
  return p + i;
}

int main(void)
{
  unsigned long n = nondet_ulong(), i = 0;
  __ESBMC_assume(n <= 8);
  __ESBMC_loop_invariant(i <= n && a[3] == 0);
  while (i < n)
  {
    *at(a, i) = 1;
    i++;
  }
  __ESBMC_assert(i == n, "end");
}
