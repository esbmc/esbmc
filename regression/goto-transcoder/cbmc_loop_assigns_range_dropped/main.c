unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  unsigned a[4] = {0, 0, 0, 0};
  unsigned i = 0, s = 0;
  __CPROVER_assume(n <= 4);
  while (i < n)
    __CPROVER_assigns(i, s, __CPROVER_object_upto(a, 4 * sizeof(unsigned)))
    __CPROVER_loop_invariant(i <= n && s == 2 * i)
  {
    a[i] = 1;
    i++;
    s += 2;
  }
  __CPROVER_assert(s == 2 * n, "sum");
  return 0;
}
