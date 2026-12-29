float nondet_float(void);

int main(void)
{
  float x = nondet_float();
  float y = 0.0f;
  if (x < 0.0f)
    return 0;
  for (int i = 0; i < 2; i++)
    y = x;
  __ESBMC_assert(y >= 0.0f, "x may be NaN");
  return 0;
}
