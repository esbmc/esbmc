unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  unsigned i = 0, s = 0;
  __CPROVER_assume(n <= 1000);
  while (i < n)
    __CPROVER_assigns(i, s)
    __CPROVER_loop_invariant(i <= n && s == 2 * i)
  {
    i++;
    s += 2;
  }
  __CPROVER_assert(s == 2 * n, "sum");
  return 0;
}
