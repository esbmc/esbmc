int nondet_int();

int main()
{
  int y = nondet_int();
  __ESBMC_assume(y > 0);
  __ESBMC_assume(y < 0);
  // True as written, so symex would discharge it before the vacuity probe.
  __ESBMC_assert(1, "marker");
  return 0;
}
