// In floating point the sum of the steps is rounded: no candidate.
int nondet_int(void);

int main(void)
{
  float x = 16777214.0f, y = 0.0f;
  while (nondet_int())
  {
    x += 1.0f;
    y += 1.0f;
  }
  __ESBMC_assert(x - 16777214.0f == y, "equal");
  return 0;
}
