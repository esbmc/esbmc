unsigned nondet_uint(void);

static unsigned step(unsigned v)
{
  unsigned tmp = 0;
  *(unsigned *)&tmp = v + 1;
  return tmp;
}

int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n <= 1000000);
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
    i = step(i);
  __ESBMC_assert(i == n + 1, "exit");
  return 0;
}
