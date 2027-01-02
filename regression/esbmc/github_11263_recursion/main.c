// Issue #11263: a recursion cut at the bound inside a callee stays dead in
// the caller.
unsigned nondet_uint(void);
static unsigned f(unsigned n)
{
  if (n == 0)
    return 0;
  return 1 + f(n - 1);
}
int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n <= 1);
  unsigned r = f(n);
  __ESBMC_assert(r == n, "f(n) == n");
  return 0;
}
