// #12432: a symex question the solver gives up on, here at a time limit,
// leaves both branches open instead of aborting the run.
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
  __ESBMC_assert(x != 5, "x is not 5");
  return z;
}
