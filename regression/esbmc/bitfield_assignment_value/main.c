int nondet_int();
long nondet_long();

struct S
{
  int i : 5;
  unsigned u : 3;
  long l : 35;
  unsigned long m : 40;
};

int main()
{
  struct S s;
  s.i = nondet_int();
  s.u = nondet_int();
  s.l = nondet_long();
  s.m = nondet_long();

  int i = s.i, r = ++s.i;
  __ESBMC_assert(r == (i == 15 ? -16 : i + 1), "++ of an int");
  unsigned u = s.u;
  __ESBMC_assert(--s.u == (u + 7) % 8, "-- of an unsigned int");
  long l = s.l;
  if (l < 100)
    __ESBMC_assert((++s.l) + 1 == l + 2, "++ of a long");
  unsigned long m = nondet_long();
  __ESBMC_assert((s.m = m) == m % (1ul << 40), "= of an unsigned long");
  __ESBMC_assert((s.l = -7) == -7, "= of a long");
  __ESBMC_assert((s.l *= 3) << 1 == -42, "*= of a long");
  return 0;
}
