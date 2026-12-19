unsigned nondet_uint(void);

unsigned *g;

static void bump(void)
{
  unsigned tmp = 0;
  *(unsigned *)&tmp = 1;
  *g += tmp;
}

int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n <= 3);
  unsigned acc = 0;
  unsigned i = 0;
  g = &acc;
  __ESBMC_loop_invariant(i <= n && acc == 0);
  while (i < n)
  {
    bump();
    i++;
  }
  __ESBMC_assert(acc == 0, "acc unchanged");
  return 0;
}
