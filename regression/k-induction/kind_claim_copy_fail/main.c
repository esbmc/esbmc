// k-induction copies the claim to the loop head for the inductive step.
// --claim 1 took the copy, which the base case never runs.
int nondet_int(void);

int main(void)
{
  unsigned x = 0;
  while (nondet_int())
    x += 3;
  __ESBMC_assert(x == 0, "never moved");
  return 0;
}
