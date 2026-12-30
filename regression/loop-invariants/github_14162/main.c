/* GitHub #14162: the loop writes through pointers that calls returned. */
unsigned long nondet_ulong(void);
int a[1000000], b[1000000];

int *at(int *p, unsigned long i)
{
  return p + i;
}

int *second(int *p, unsigned long i)
{
  int *q = b;
  if (i % 2)
    q = at(p, i);
  return q;
}

int main(void)
{
  unsigned long n = nondet_ulong(), i = 0;
  __ESBMC_assume(n <= 1000000);
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
  {
    int *q = at(a, i);
    *q = 1;
    *second(a, i) = 2;
    i++;
  }
  __ESBMC_assert(i == n, "end");
}
