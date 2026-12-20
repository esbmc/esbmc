extern void abort(void);
extern int __VERIFIER_nondet_int(void);
void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
void __VERIFIER_assert(int cond)
{
  if (!cond)
  {
    reach_error();
    abort();
  }
}
void check_even(unsigned int v)
{
  unsigned int r = v % 2;
  __VERIFIER_assert(r == 0);
}
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int())
    x += 2;
  check_even(x);
  return 0;
}
