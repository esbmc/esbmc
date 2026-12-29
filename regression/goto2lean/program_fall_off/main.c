int nondet_int(void);
int f(int a) {
  if (a > 0)
    return a + 1;
}
int check(int x) {
  int r = 7;
  r = f(x);
  f(x);
  __ESBMC_assert(r == 7, "r");
  return r;
}
