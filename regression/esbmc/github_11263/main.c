// Issue #11263
unsigned nondet_uint(void);
char nondet_char(void);

static void fill(char *a, unsigned n)
{
  for (unsigned i = 0; i < n; i++)
    a[i] = nondet_char() | 1; /* never 0 */
}

int main(void)
{
  char a[2] = {0, 0};
  unsigned n = nondet_uint();
  __ESBMC_assume(n >= 1 && n <= 2);
  fill(a, n);
  __ESBMC_assert(a[n - 1] != 0, "last element written");
  return 0;
}
