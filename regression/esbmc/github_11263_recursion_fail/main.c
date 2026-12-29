// Issue #11263: a recursion cut at the bound inside a callee stays dead in
// the caller; the caller's assertion still fails on n == 0.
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
  __ESBMC_assert(r != 0, "f(n) != 0");
  return 0;
}
