extern void abort(void);
extern void __assert_fail(const char *, const char *, unsigned int, const char *) __attribute__((__nothrow__, __leaf__)) __attribute__((__noreturn__));
void reach_error() { __assert_fail("0", "main.c", 3, "reach_error"); }
int __VERIFIER_nondet_int(void);
void V(int c) { if (!c) { reach_error(); abort(); } }
/* The SV-COMP reach_error, through __assert_fail, then abort() (#11675). */
int main() {
  int j = __VERIFIER_nondet_int(), k = __VERIFIER_nondet_int(), n = __VERIFIER_nondet_int();
  if (!((j == n) && (k == n) && (n > 0))) return 0;
  while (1) { V(j == k && (j > 0 || k == 0)); if (!(j > 0)) break; j--; k--; }
  V(k == 0);
  return 0;
}
