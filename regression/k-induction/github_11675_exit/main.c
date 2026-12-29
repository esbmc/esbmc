extern void exit(int);
int __VERIFIER_nondet_int(void);
void reach_error(void) { __ESBMC_assert(0, "R"); }
void V(int c) { if (!c) { reach_error(); exit(1); } }
/* exit() runs its atexit handlers through function pointers, so the loop
   writes through a pointer and cannot exit at the bound (#11675). */
int main() {
  int j = __VERIFIER_nondet_int(), k = __VERIFIER_nondet_int(), n = __VERIFIER_nondet_int();
  if (!((j == n) && (k == n) && (n > 0))) return 0;
  while (1) { V(j == k && (j > 0 || k == 0)); if (!(j > 0)) break; j--; k--; }
  V(k == 0);
  return 0;
}
