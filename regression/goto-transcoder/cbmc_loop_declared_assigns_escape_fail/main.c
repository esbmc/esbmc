unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  __CPROVER_assume(n <= 4);
  unsigned a[4] = {1, 1, 1, 1};
  unsigned b[4] = {1, 1, 1, 1};
  unsigned *p;
  unsigned i = 0;
  while (i < n)
    __CPROVER_assigns(i, p, __CPROVER_object_upto(a, 4 * sizeof(unsigned)))
    __CPROVER_loop_invariant(i <= n)
  {
    p = (i == 1) ? &b[i] : &a[i];
    *p = 0;
    i++;
  }
  __CPROVER_assert(b[1] == 1, "b is untouched");
  return 0;
}
