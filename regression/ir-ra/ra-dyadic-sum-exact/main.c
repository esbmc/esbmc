extern int __VERIFIER_nondet_int(void);

int main(void)
{
  double a = __VERIFIER_nondet_int() ? 1.0 : 0.5;
  /* 0.5 + 1.0 is exactly 1.5 in IEEE 754. */
  __ESBMC_assert(a + 1.0 >= 1.5, "dyadic sum");
  return 0;
}
