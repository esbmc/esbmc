// x takes 2^32 iterations to repeat, too many for the recurrent-state check,
// but no state reaches the exit, which the inductive step shows. The divergence
// check cannot tell that the condition always holds.
unsigned __VERIFIER_nondet_uint(void);

int main(void)
{
  unsigned x = __VERIFIER_nondet_uint();
  while (x % 2 < 2)
    x++;
  return 0;
}
