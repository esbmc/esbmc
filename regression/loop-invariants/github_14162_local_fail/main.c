/* GitHub #14162: the result may be the argument or a global array. */
unsigned long nondet_ulong(void);
int a[8], b[8];

int *pick(int *p, unsigned long i)
{
  int *q = p;
  if (i > 3)
    q = b;
  return q + i;
}

int main(void)
{
  unsigned long n = nondet_ulong(), i = 0;
  __ESBMC_assume(n <= 8);
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
  {
    *pick(a, i) = 1;
    i++;
  }
  __ESBMC_assert(b[7] == 0, "b is written");
}
