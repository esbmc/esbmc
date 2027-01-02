int nondet_int();
int main() {
  int x = nondet_int(), y = nondet_int();
  __ESBMC_assume(x == y);
  __ESBMC_assume(x != y);
  __ESBMC_assert(1, "marker");
  return 0;
}
