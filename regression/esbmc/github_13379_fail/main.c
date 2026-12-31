// #13379: the index is out of bounds above only; a[7] == 0 rules out below.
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
  b[a[7] + 2] = 1;
  return 0;
}
