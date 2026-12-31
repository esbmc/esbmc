extern float __VERIFIER_nondet_float(void);

int main(void)
{
  float x = __VERIFIER_nondet_float();
  __ESBMC_assume(x > 0.0f && x < 1e-44f);
  float h = x / 2.0f;
  __ESBMC_assert(h * 2.0f == x, "halving a subnormal loses a bit");
  return 0;
}
