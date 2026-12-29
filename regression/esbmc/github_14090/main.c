int nondet_int();
long nondet_long();
signed char nondet_schar();

int main()
{
  int x = nondet_int();
  if (x == 2)
  {
    __ESBMC_assert((x & ~1 & ~4) == 2, "and");
    __ESBMC_assert((x | -8 | 1) == -5, "or");
    __ESBMC_assert((x ^ -1 ^ 4) == -7, "xor");
  }
  if ((x & -4 & -2) == 0)
    __ESBMC_assert(x >= 0 && x < 4, "low bits only");

  long l = nondet_long();
  if (l < 0)
    __ESBMC_assert((l & -2 & -5) < 0, "sign of a long");

  signed char c = nondet_schar();
  if (c < 0)
    __ESBMC_assert((c & ~1 & ~4) < 0, "sign of a promoted char");
  return 0;
}
