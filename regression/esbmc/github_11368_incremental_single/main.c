int nondet_int();
int main() {
  unsigned s = 0;
  int n = nondet_int();
  __ESBMC_assume(n > 0 && n < 20);
  for (int i = 0; i < n; i++)
    s = 1;
  __ESBMC_assert(1, "t");
  __ESBMC_assert(s <= 1, "s");
  return 0;
}
