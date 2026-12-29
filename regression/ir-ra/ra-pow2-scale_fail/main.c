extern float __VERIFIER_nondet_float(void);

int main(void)
{
  float x = __VERIFIER_nondet_float();
  __ESBMC_assume(x > 2e38f && x < 3.4e38f);
  float d = x * 2.0f;
  __ESBMC_assert(d / 2.0f == x, "doubling overflows to infinity");
  return 0;
}
