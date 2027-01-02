// The bound x <= INT_MAX - 1 comes from the overflow check on x + 1, which the
// eighth iteration violates, so it must not reach the inductive step.
int __VERIFIER_nondet_int(void);

int main()
{
  int x = 2147483640;
  while (__VERIFIER_nondet_int())
    x = x + 1;
  return x;
}
