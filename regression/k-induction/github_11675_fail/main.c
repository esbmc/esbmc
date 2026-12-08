extern void abort(void);
int __VERIFIER_nondet_int(void);
void reach_error(void) { __ESBMC_assert(0, "R"); }
void V(int c) { if (!c) { reach_error(); abort(); } }
int main() {
  int j = __VERIFIER_nondet_int(), k = __VERIFIER_nondet_int(), n = __VERIFIER_nondet_int();
  if (!((j == n) && (k == n) && (n > 0))) return 0;
  while (1) { V(j == k && (j > 0 || k == 0)); if (!(j > 0)) break; j--; k -= 2; }
  V(k == 0);
  return 0;
}
