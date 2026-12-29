unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  __CPROVER_assume(n >= 1 && n <= 4);
  unsigned a[4] = {1, 1, 1, 1};
  unsigned *p;
  unsigned i = 0;
  while (i < n)
    __CPROVER_assigns(i, p, __CPROVER_object_upto(a, 4 * sizeof(unsigned)))
    __CPROVER_loop_invariant(i <= n)
  {
    p = &a[i];
    *p = 0;
    i++;
  }
  __CPROVER_assert(a[0] == 1, "a[0] is untouched");
  return 0;
}
