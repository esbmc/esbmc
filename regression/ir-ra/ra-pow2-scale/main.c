extern float __VERIFIER_nondet_float(void);

int main(void)
{
  float x = __VERIFIER_nondet_float();
  __ESBMC_assume(x > 1.0f && x < 1e30f);
  float h = x / 2.0f;
  __ESBMC_assert(h * 2.0f == x, "halve then double");
  float d = x * 2.0f;
  __ESBMC_assert(d / 2.0f == x, "double then halve");
  return 0;
}
