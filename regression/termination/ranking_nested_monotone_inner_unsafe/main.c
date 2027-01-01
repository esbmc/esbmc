// Soundness regression: the inner has a non-unit-step assign (r := r
// + 2). The monotone-counter refinement MUST NOT fire — its formula
// (post r == pre_r + N * 1) would over-count by half. With the
// detector restricted to ±1 steps, this falls back to pure havoc,
// and no measure from the OUTER's guard decreases. The synthesised
// measure y does (#13764): y > 0 before the inner loop, y <= 0 after.
//
// ranking_nested_step_two_unsafe pins the refinement's step-size guard.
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
