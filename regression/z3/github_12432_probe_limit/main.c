// #12432: --smt-symex-probe-time-limit stops a symex question the solver
// cannot answer quickly and keeps both branches open.
unsigned long long nondet_ull();

int main()
{
  unsigned long long x = nondet_ull(), y = nondet_ull();
  int z = 0;
  // The guard probe has to factor 2654435761 * 3221225473.
  if (
    (x * y == 8550536089775339953ULL) & (x > 1) & (y > 1) &
    (x < 4294967296ULL) & (y < 4294967296ULL))
    z = 1;
  __ESBMC_assert(z >= 0, "z is never negative");
  return z;
}
