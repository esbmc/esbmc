unsigned nondet_uint(void);
int nondet_int(void);

int main(void)
{
  unsigned x = nondet_uint();
  __ESBMC_assume(x == 0x80000000u);
  __ESBMC_assert((x << 1u) == 0, "the top bit is shifted out");

  int y = nondet_int();
  __ESBMC_assume(y == 0x40000001);
  __ESBMC_assert((y << 2) == 4, "bits above the width are dropped");

  unsigned z = nondet_uint();
  __ESBMC_assume(z >= 1 && z <= 4);
  __ESBMC_assert((z << 3u) >= 8 && (z << 3u) <= 32, "z << 3 is in [8,32]");
  __ESBMC_assert((z << 3) <= 32, "signed count of an unsigned operand");

  int n = nondet_int();
  __ESBMC_assume(n >= -4 && n <= -2);
  __ESBMC_assert((n << 1) >= -8 && (n << 1) <= -4, "n << 1 is in [-8,-4]");

  int s = nondet_int();
  __ESBMC_assume(s >= 0);
  __ESBMC_assert(s > 30 || (y >> s) >= 1, "count without an upper bound");
  return 0;
}
