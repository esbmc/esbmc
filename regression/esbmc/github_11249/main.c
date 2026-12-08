int nondet_int();
int main() {
  int a[1][3];
  a[0][0] = nondet_int();
  a[0][1] = nondet_int();
  a[0][2] = nondet_int();
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 3);
  __ESBMC_assert(a[0][k] != 5, "a[0][k] != 5");
  return 0;
}
