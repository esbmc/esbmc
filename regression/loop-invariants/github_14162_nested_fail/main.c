/* GitHub #14162: a call's result is an argument of the same function. */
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
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
  {
    *at(at(a, i), 0) = 1;
    i++;
  }
  __ESBMC_assert(a[0] == 0, "a is written");
}
