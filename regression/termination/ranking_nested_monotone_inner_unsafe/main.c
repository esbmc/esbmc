// Soundness regression: the inner has a non-unit-step assign (r := r
// + 2). The monotone-counter refinement MUST NOT fire — its formula
// (post r == pre_r + N * 1) would under-count by half. The inner loop is
// summarised by its exit condition instead: y > 0 before it and y <= 0
// after it, so y ranks the outer loop.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = __VERIFIER_nondet_int();
  int y = __VERIFIER_nondet_int();
  if (x <= 0 || y <= 0)
    return 0;
  int r = 0;
  while (x == y && x > 0)
  {
    while (y > 0)
    {
      x = x - 1;
      y = y - 1;
      r = r + 2; // non-unit step — refinement must NOT fire
    }
  }
  return r;
}
