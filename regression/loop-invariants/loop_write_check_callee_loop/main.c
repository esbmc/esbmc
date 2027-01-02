unsigned nondet_uint(void);

unsigned a_count_to(unsigned k)
{
  unsigned t = 0;
  __ESBMC_loop_invariant(t <= k);
  while (t < k)
    t++;
  return t;
}

unsigned zz_sum(unsigned n)
{
  unsigned i = 0, s = 0;
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
  {
    s += a_count_to(2);
    i++;
  }
  return i;
}

int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n <= 3);
  unsigned r = zz_sum(n);
  __ESBMC_assert(r == n, "exit");
  return 0;
}
