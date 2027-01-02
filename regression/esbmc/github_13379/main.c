// #13379: under --no-assertions, __VERIFIER_assert only assumes its condition,
// so the loop that calls it is not summarised as one iteration.
extern int __VERIFIER_nondet_int(void);
extern void abort(void);
void reach_error(void) {}
void __VERIFIER_assert(int cond)
{
  if (!cond)
  {
    reach_error();
    abort();
  }
}
int a[100], b[2];
int main(void)
{
  int i;
  for (i = 0; i < 100; i++)
    a[i] = __VERIFIER_nondet_int();
  for (i = 0; i < 100; i++)
    __VERIFIER_assert(a[i] == 0);
  b[a[7]] = 1;
  return 0;
}
