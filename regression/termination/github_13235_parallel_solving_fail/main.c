// The first loop ends and the second runs forever for any x != 0, so only the
// recurrent-state check shows it: the inductive step can skip the second loop.
extern int __VERIFIER_nondet_int(void);
int main(void)
{
  int n = __VERIFIER_nondet_int();
  int i;
  for (i = 0; i < n; i++)
    ;
  int x = __VERIFIER_nondet_int();
  while (x != 0)
    ;
  return 0;
}
