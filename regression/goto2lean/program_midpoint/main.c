unsigned nondet_uint(void);
/* LLM-style candidate: midpoint of [lo, hi] */
unsigned mid(unsigned lo, unsigned hi) {
  return (lo + hi) / 2;
}
int main(void) {
  unsigned lo = nondet_uint(), hi = nondet_uint();
  __ESBMC_assume(lo <= hi);
  unsigned m = mid(lo, hi);
  __ESBMC_assert(lo <= m && m <= hi, "m in range");
  return 0;
}
