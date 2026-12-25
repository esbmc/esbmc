// x runs through all 8 values, so the loop ends within 8 iterations. The
// ranking check cannot show that, so every k looks for a recurrent state first.
extern int __VERIFIER_nondet_int(void);
int main(void)
{
  unsigned x = __VERIFIER_nondet_int() & 7;
  while (x != 5)
    x = (x * 5 + 3) & 7;
  return 0;
}
