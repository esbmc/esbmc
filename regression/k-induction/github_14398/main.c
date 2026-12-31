// #14398: one iteration proves the claim from any state at the loop head.
int main(void)
{
  unsigned s = 1;
  while (__VERIFIER_nondet_int())
  {
    s = 2 * __VERIFIER_nondet_uint();
    __ESBMC_assert(s % 2 == 0, "s is even");
  }
  return 0;
}
