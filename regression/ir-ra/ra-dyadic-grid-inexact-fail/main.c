extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int c = __VERIFIER_nondet_int();
  __ESBMC_assume(c);
  double a = c ? 0.1 : 0.5;
  /* 0.1 * 3 is 0.30000000000000004 in IEEE 754, not 0.3. */
  __ESBMC_assert(a * 3.0 == 0.3, "0.1 is not on the dyadic grid");
  return 0;
}
