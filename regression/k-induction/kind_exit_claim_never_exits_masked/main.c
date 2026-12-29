extern int __VERIFIER_nondet_int(void);
/* The exit test is never true: see kind_exit_claim_never_exits. */
int main(void)
{
  unsigned int x = 0;
  while ((__VERIFIER_nondet_int() & 0) == 0)
  {
    __ESBMC_assert(x < 10, "Q");
    x++;
  }
  __ESBMC_assert(x >= 100, "P");
  return 0;
}
