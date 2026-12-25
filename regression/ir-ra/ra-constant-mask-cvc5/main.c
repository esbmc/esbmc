int main()
{
  long x;
  unsigned long u;
  __ESBMC_assert((x & 15) + (x & -16) == x, "low and high bits");
  __ESBMC_assert((x | 6) - (x ^ 6) == (x & 6), "or, xor and and agree");
  __ESBMC_assert((u & 0xF0) <= 0xF0, "middle bits");
  // Nine runs of ones: encoded through a bit-vector.
  __ESBMC_assume(x == 0x2AAAB);
  __ESBMC_assert((x & 0x15555) == 1, "sparse mask");
  return 0;
}
