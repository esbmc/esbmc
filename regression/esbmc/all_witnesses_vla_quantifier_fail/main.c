/* Reads under a quantifier have no single index: every element counts. */
int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n == 2 || n == 3);
  char a[n];
  int k;
  __ESBMC_assume(
    __ESBMC_forall(&k, !(k >= 0 && k < n) || a[k] == 5 || a[k] == 6));
  __ESBMC_assert(n < 0, "quantified");
  return 0;
}
