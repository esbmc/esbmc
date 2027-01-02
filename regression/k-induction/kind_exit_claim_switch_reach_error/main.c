extern void abort(void);
extern int __VERIFIER_nondet_int(void);
/* The switch opens reach_error with a LOCATION instruction. */
void reach_error(void)
{
  switch (0)
  {
  default:;
  }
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
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int())
    x += 2;
  __VERIFIER_assert(x % 2 == 0);
  return 0;
}
